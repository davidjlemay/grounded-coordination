"""
Re-pairing nulls for the centered H1 test, and the branch contrast on the alignment residual.

Rebuttal work package WP-A (docs/iclr2027/REBUTTAL_EXPERIMENT_PLAN.md, E3/E4).

Why this exists
---------------
``grounding_estimator.random_rotation_null`` shuffles ROWS. Rows are (episode, turn) pairs, so the
row null re-pairs agent A at (episode i, turn t) with agent B at (episode j, turn t') for any t'.
After within-episode centering much of the remaining variance is the between-turn mean, which both
agents share by construction (they read the same turn of the same script). The row null destroys
that shared turn structure while the observed pairing keeps it, so a low observed PR relative to
the row null can come from turn position alone.

``episode_permutation`` re-pairs WHOLE episodes and keeps every row's turn index fixed, optionally
within surface-content strata and optionally requiring that the partner differ on a label
(grounding branch). ``pr_null`` evaluates the PR null for any such permutation generator and, with
a plain row shuffle, reproduces ``random_rotation_null`` exactly (same RNG stream, same ops).

Pairing convention
------------------
``pr_null`` applies ``perm`` to A's rows, exactly as ``random_rotation_null`` does: B's row r is
paired with A's row perm[r]. For a bijective re-pairing this is the same null as re-pairing B with
A fixed (PR is invariant to a common reordering of rows), so "re-pair B's episode, A fixed" and
"re-pair A's episode, B fixed" give the same distribution. Only the ``require_differ`` scheme can be
non-bijective (see ``episode_permutation``); there the duplicated side is A.

All estimator math (PCA, Procrustes, PR, centering) is imported from utils.grounding_estimator.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .grounding_estimator import (
    center_by_scenario,
    pca_filter,
    participation_ratio,
    procrustes,
)


# ---------------------------------------------------------------------------
# Episode layout
# ---------------------------------------------------------------------------

def episode_layout(scenario_ids: np.ndarray, turn_idx: np.ndarray) -> Dict[str, np.ndarray]:
    """Index the rows by (episode, turn).

    Returns dict with
      episodes   [n_ep]          unique scenario ids (sorted, np.unique order)
      ep_of_row  [n]             episode index of each row
      turn_pos   [n]             position of each row's turn in ``turns``
      turns      [n_turn]        sorted unique turn indices
      lookup     [n_ep, n_turn]  row index of (episode, turn)

    Raises ValueError if any (episode, turn) is duplicated or missing (episodes must be balanced,
    otherwise a whole-episode re-pairing that keeps turn fixed is not defined).
    """
    sids = np.asarray(scenario_ids)
    tix = np.asarray(turn_idx)
    if sids.shape != tix.shape or sids.ndim != 1:
        raise ValueError("scenario_ids and turn_idx must be 1-D arrays of equal length")
    episodes, ep_of_row = np.unique(sids, return_inverse=True)
    turns, turn_pos = np.unique(tix, return_inverse=True)
    n_ep, n_turn = len(episodes), len(turns)
    counts = np.zeros((n_ep, n_turn), dtype=np.int64)
    np.add.at(counts, (ep_of_row, turn_pos), 1)
    if counts.max() > 1:
        raise ValueError("duplicate (scenario_id, turn_idx) rows")
    if counts.min() < 1:
        raise ValueError("unbalanced episodes: some (scenario_id, turn_idx) rows are missing")
    lookup = np.empty((n_ep, n_turn), dtype=np.int64)
    lookup[ep_of_row, turn_pos] = np.arange(len(sids))
    return dict(episodes=episodes, ep_of_row=ep_of_row, turn_pos=turn_pos, turns=turns, lookup=lookup)


def _episode_labels(row_labels: np.ndarray, ep_of_row: np.ndarray, n_ep: int, name: str) -> np.ndarray:
    """Collapse a per-row label to a per-episode label, asserting it is constant within episode."""
    row_labels = np.asarray(row_labels)
    if row_labels.shape[0] != ep_of_row.shape[0]:
        raise ValueError(f"{name} must have one entry per row")
    first_row = np.full(n_ep, -1, dtype=np.int64)
    # first occurrence of each episode
    order = np.argsort(ep_of_row, kind="stable")
    eps_sorted = ep_of_row[order]
    starts = np.flatnonzero(np.r_[True, eps_sorted[1:] != eps_sorted[:-1]])
    first_row[eps_sorted[starts]] = order[starts]
    ep_labels = row_labels[first_row]
    if not np.array_equal(ep_labels[ep_of_row], row_labels):
        raise ValueError(f"{name} must be constant within each episode")
    return ep_labels


def _random_derangement(m: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random permutation of range(m) with no fixed points (rejection sampling; m >= 2)."""
    ar = np.arange(m)
    while True:
        p = rng.permutation(m)
        if not np.any(p == ar):
            return p


def episode_permutation(
    scenario_ids: np.ndarray,
    turn_idx: np.ndarray,
    rng: np.random.Generator,
    strata: Optional[np.ndarray] = None,          # per-row cell label; partner drawn within cell
    require_differ: Optional[np.ndarray] = None,  # per-row label partner must differ on
) -> Tuple[np.ndarray, int]:
    """Row index array that re-pairs whole episodes, keeping each row's turn fixed.
    Returns (perm, n_unpaired).

    Row r (episode i, turn t) is mapped to row (sigma(i), t): every turn of episode i is paired
    with the same partner episode, so within-episode structure stays intact, and turn alignment is
    preserved exactly (turn_idx[perm] == turn_idx).

    Partner rule sigma(i) != i, drawn
      - within ``strata`` cells if given (else from all episodes);
      - from episodes whose ``require_differ`` label differs from i's if given.

    Sampling scheme:
      - require_differ is None: sigma is a uniform random derangement within each stratum, so the
        re-pairing is a bijection (each partner used exactly once), the closest analogue of the
        row shuffle.
      - require_differ given: a bijection is impossible when the label groups in a cell have
        unequal sizes, so episodes in each label group are assigned to the (shuffled) pool of
        eligible partners cyclically ("balanced with replacement"): when the pool is at least as
        large as the group every partner is distinct; otherwise each pool member is reused
        floor/ceil(|group|/|pool|) times. When the two groups have equal size this is a bijection.

    An episode with no eligible partner (singleton stratum, or no episode with a differing label in
    its stratum) keeps its own pairing (sigma(i) = i) and is counted in n_unpaired (episodes, not
    rows). n_unpaired is deterministic given the labels.

    Labels are validated to be constant within each episode.
    """
    lay = episode_layout(scenario_ids, turn_idx)
    ep_of_row, turn_pos, lookup = lay["ep_of_row"], lay["turn_pos"], lay["lookup"]
    n_ep = lookup.shape[0]

    if strata is None:
        ep_strata = np.zeros(n_ep, dtype=np.int64)
    else:
        ep_strata = _episode_labels(strata, ep_of_row, n_ep, "strata")
    ep_differ = None
    if require_differ is not None:
        ep_differ = _episode_labels(require_differ, ep_of_row, n_ep, "require_differ")

    sigma = np.arange(n_ep)
    n_unpaired = 0
    for s in np.unique(ep_strata):  # sorted order -> deterministic RNG consumption
        G = np.flatnonzero(ep_strata == s)
        if ep_differ is None:
            if len(G) < 2:
                n_unpaired += len(G)
                continue
            sigma[G] = G[_random_derangement(len(G), rng)]
        else:
            labs = ep_differ[G]
            for v in np.unique(labs):
                members = G[labs == v]
                pool = G[labs != v]
                if len(pool) == 0:
                    n_unpaired += len(members)
                    continue
                pool_sh = pool[rng.permutation(len(pool))]
                mem_sh = members[rng.permutation(len(members))]
                sigma[mem_sh] = pool_sh[np.arange(len(mem_sh)) % len(pool_sh)]

    perm = lookup[sigma[ep_of_row], turn_pos]
    return perm, int(n_unpaired)


def row_permutation_fn(n: int) -> Callable[[np.random.Generator], np.ndarray]:
    """The existing null's re-pairing: any row with any row (rng.permutation(n))."""
    return lambda rng: rng.permutation(n)


def episode_permutation_fn(
    scenario_ids: np.ndarray,
    turn_idx: np.ndarray,
    strata: Optional[np.ndarray] = None,
    require_differ: Optional[np.ndarray] = None,
) -> Tuple[Callable[[np.random.Generator], np.ndarray], int]:
    """Wrap episode_permutation as a perm_fn for pr_null. Returns (perm_fn, n_unpaired).

    Validates the layout once up front; n_unpaired is deterministic, so it is computed from a
    throwaway draw.
    """
    _, n_unpaired = episode_permutation(scenario_ids, turn_idx, np.random.default_rng(0),
                                        strata=strata, require_differ=require_differ)

    def perm_fn(rng: np.random.Generator) -> np.ndarray:
        return episode_permutation(scenario_ids, turn_idx, rng,
                                   strata=strata, require_differ=require_differ)[0]

    return perm_fn, n_unpaired


# ---------------------------------------------------------------------------
# PR null
# ---------------------------------------------------------------------------

def pr_null(xA_p: np.ndarray, xB_p: np.ndarray, perm_fn, n_perms: int, seed: int) -> Tuple[float, float]:
    """PR null mean/std; perm_fn(rng) -> perm. With perm_fn = row shuffle it must equal
    grounding_estimator.random_rotation_null exactly for the same seed.

    Mirrors random_rotation_null line for line: one Generator seeded once, Procrustes refit on each
    re-paired sample (xA_p[perm] vs xB_p), Sigma = delta^T delta / n, PR of Sigma. PCA is NOT refit
    (same as the existing null). Under an episode re-pairing no re-centering is needed: each
    episode is already centered and whole episodes are paired.
    """
    prs = pr_null_samples(xA_p, xB_p, perm_fn, n_perms, seed)
    return float(np.mean(prs)), float(np.std(prs))


def pr_null_samples(xA_p: np.ndarray, xB_p: np.ndarray, perm_fn, n_perms: int, seed: int) -> List[float]:
    """The individual null PRs behind pr_null (same RNG stream), for permutation p-values."""
    return null_samples(xA_p, xB_p, perm_fn, n_perms, seed)["pr"]


def null_samples(xA_p: np.ndarray, xB_p: np.ndarray, perm_fn, n_perms: int, seed: int) -> Dict[str, List[float]]:
    """Per-permutation PR and residual magnitude tr(Sigma) under the same re-pairings.

    PR is identical (same RNG stream, same ops) to pr_null / random_rotation_null. tr(Sigma) =
    E||delta||^2 is the quantity Procrustes minimizes, so "observed below null" unambiguously
    means "the real pairing aligns better". PR does not have that property: it is a shape
    statistic, and a mispairing that adds a few large residual directions LOWERS PR (see
    test_null_controls._gauss_episodes). Report both.
    """
    rng = np.random.default_rng(seed)
    n = xA_p.shape[0]
    prs, traces = [], []
    for _ in range(n_perms):
        perm = perm_fn(rng)
        _, delta = procrustes(xA_p[perm], xB_p)
        Sigma = delta.T @ delta / n
        prs.append(participation_ratio(Sigma))
        traces.append(float(np.trace(Sigma)))
    return dict(pr=prs, trace=traces)


DEGENERATE_STD_FRACTION = 0.1


def summarize_null(observed: float, samples: Sequence[float], ref_std: Optional[float] = None) -> Dict:
    """mean, std, z, p_perm, null min/max, and a degeneracy flag.

    degenerate = null std < DEGENERATE_STD_FRACTION * ref_std (ref_std = the row null's std for the
    same statistic). A degenerate null has too few effectively distinct re-pairings for a Gaussian
    z to mean anything; z is then reported as None and the write-up must use p_perm (whose
    resolution is 1 / (n_perms + 1)). degenerate is None when no ref_std is available.
    """
    s = np.asarray(samples, dtype=float)
    mean, std = float(np.mean(s)), float(np.std(s))
    degenerate = None if ref_std is None else bool(std < DEGENERATE_STD_FRACTION * ref_std)
    z = null_z(observed, mean, std)
    return dict(observed=float(observed), mean=mean, std=std, z=None if degenerate else z,
                z_raw=z, p_perm=perm_p_value(observed, s), null_min=float(s.min()),
                null_max=float(s.max()), degenerate=degenerate)


def pairing_repeat_prob(
    scenario_ids: np.ndarray,
    turn_idx: np.ndarray,
    strata: Optional[np.ndarray] = None,
    require_differ: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """How much an episode_permutation null actually varies between draws.

    repeat_prob = mean over episodes of P(same partner in two independent draws) =
    1 / (#eligible partners), or 1 for an unpaired episode. The row/turn null over 2000 episodes
    gives ~5e-4; values near 1 mean the null is close to a single fixed re-pairing, so its SD is
    small by construction. forced = episodes with exactly one eligible partner (or with an
    eligible pool of size 1 under require_differ, which also maps every episode of the other
    group onto that one partner).
    """
    lay = episode_layout(scenario_ids, turn_idx)
    n_ep = lay["lookup"].shape[0]
    ep_strata = (np.zeros(n_ep, dtype=np.int64) if strata is None
                 else _episode_labels(strata, lay["ep_of_row"], n_ep, "strata"))
    ep_differ = (None if require_differ is None
                 else _episode_labels(require_differ, lay["ep_of_row"], n_ep, "require_differ"))
    rep = np.ones(n_ep)
    for s in np.unique(ep_strata):
        G = np.flatnonzero(ep_strata == s)
        if ep_differ is None:
            if len(G) >= 2:
                rep[G] = 1.0 / (len(G) - 1)
        else:
            for v in np.unique(ep_differ[G]):
                members = G[ep_differ[G] == v]
                p = int(np.sum(ep_differ[G] != v))
                if p > 0:
                    rep[members] = 1.0 / p
    return dict(repeat_prob=float(rep.mean()), n_forced_or_unpaired=int(np.sum(rep == 1.0)))


def perm_p_value(observed_pr: float, null_prs: Sequence[float]) -> float:
    """One-sided permutation p-value for "observed PR is lower than the null":
    (1 + #{null <= observed}) / (1 + n_perms)."""
    null_prs = np.asarray(null_prs)
    return float((1 + np.sum(null_prs <= observed_pr)) / (1 + len(null_prs)))


def null_z(observed_pr: float, null_mean: float, null_std: float) -> float:
    """z = (null_mean - observed) / null_std. Positive = real pairing better aligned than the null
    (the paper's convention: Qwen2.5-32B (3.472 - PR) / 0.200 = 3.24)."""
    if null_std <= 0 or not np.isfinite(null_std):
        return float("nan")
    return float((null_mean - observed_pr) / null_std)


# ---------------------------------------------------------------------------
# Centered configuration (mirrors evaluate.py --center_by_scenario)
# ---------------------------------------------------------------------------

def centered_projection(
    xA: np.ndarray,
    xB: np.ndarray,
    scenario_ids: Sequence[str],
    pca_threshold: float = 0.95,
    center: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """center_by_scenario on each side, then pca_filter on each side, truncate to the common k.

    Exactly the preprocessing evaluate.run_full_analysis(center_by_scenario_flag=True) ->
    grounding_metrics_from_activations applies before random_rotation_null, so the observed PR and
    the row null computed from this match analysis_centered.json for the same run.
    """
    if center:
        xA = center_by_scenario(xA, list(scenario_ids))
        xB = center_by_scenario(xB, list(scenario_ids))
    xA_p, _ = pca_filter(xA, pca_threshold)
    xB_p, _ = pca_filter(xB, pca_threshold)
    k = min(xA_p.shape[1], xB_p.shape[1])
    return xA_p[:, :k], xB_p[:, :k], k


# ---------------------------------------------------------------------------
# Surface cells
# ---------------------------------------------------------------------------

_BG_RE = re.compile(r"exactly one (\w+): ([\w ]+?)\.")
_QUERY_RE = re.compile(r"which specific item to (.+?)\?")


def parse_surface_cell(background: str, query: str) -> Tuple[str, str, str]:
    """(item, color, verb) from a dialogue's background ("... exactly one bag: brown bag. ...") and
    query ("Does the Follower know which specific item to place in the bin? ...").

    color is the leading words of the item phrase (e.g. "brown" from "brown bag")."""
    m = _BG_RE.search(background)
    q = _QUERY_RE.search(query)
    if m is None or q is None:
        raise ValueError(f"cannot parse surface cell from background={background!r} query={query!r}")
    item, phrase = m.group(1), m.group(2).strip()
    words = phrase.split()
    if words[-1] != item:
        raise ValueError(f"item phrase {phrase!r} does not end in item {item!r}")
    color = " ".join(words[:-1])
    return item, color, q.group(1).strip()


# ---------------------------------------------------------------------------
# Branch contrast (E4)
# ---------------------------------------------------------------------------

def frame_basis(delta: np.ndarray, r_F: int) -> np.ndarray:
    """F_hat = eigenvectors of Sigma = delta^T delta / n with the r_F smallest eigenvalues
    (Theorem 1's "smallest residual eigenvalue = frame"). Returns [k, r_F]."""
    n = delta.shape[0]
    Sigma = delta.T @ delta / n
    evals, evecs = np.linalg.eigh(Sigma)
    order = np.argsort(evals)
    return evecs[:, order[:r_F]]


def branch_contrast(
    delta: np.ndarray,
    F_hat: np.ndarray,
    scenario_ids: np.ndarray,
    turn_idx: np.ndarray,
    unresolved: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict:
    """Per turn and branch: tr Sigma_in = E||F_hat^T delta||^2 and tr Sigma_out = E||P_perp delta||^2
    (second moments, matching Sigma = delta^T delta / n used everywhere else), with the difference
    (unresolved - resolved) and an episode-bootstrap 95% percentile CI.

    delta, F_hat are held fixed (fit once on all rows); the bootstrap resamples episodes with
    replacement within each branch (branch sizes fixed), keeping each episode's turns together.

    unresolved: per-row bool (True = gt_B_knows False), constant within episode.
    """
    lay = episode_layout(scenario_ids, turn_idx)
    lookup = lay["lookup"]
    n_ep = lookup.shape[0]
    unres_ep = _episode_labels(np.asarray(unresolved, dtype=bool), lay["ep_of_row"], n_ep, "unresolved")

    delta = np.asarray(delta, dtype=np.float64)
    q_tot = (delta ** 2).sum(axis=1)
    if F_hat.shape[1] > 0:
        q_in = ((delta @ np.asarray(F_hat, dtype=np.float64)) ** 2).sum(axis=1)
    else:
        q_in = np.zeros_like(q_tot)
    q_out = q_tot - q_in

    res_idx = np.flatnonzero(~unres_ep)
    unr_idx = np.flatnonzero(unres_ep)
    if len(res_idx) == 0 or len(unr_idx) == 0:
        raise ValueError("branch contrast needs both branches")

    rng = np.random.default_rng(seed)
    boot_r = rng.integers(0, len(res_idx), size=(n_boot, len(res_idx)))
    boot_u = rng.integers(0, len(unr_idx), size=(n_boot, len(unr_idx)))

    def block(q_row: np.ndarray) -> Dict[str, List[float]]:
        Q = q_row[lookup]                     # [n_ep, n_turn]
        Qr, Qu = Q[res_idx], Q[unr_idx]
        m_r, m_u = Qr.mean(axis=0), Qu.mean(axis=0)
        diff = m_u - m_r
        boot_diff = Qu[boot_u].mean(axis=1) - Qr[boot_r].mean(axis=1)   # [n_boot, n_turn]
        lo, hi = np.percentile(boot_diff, [2.5, 97.5], axis=0)
        return dict(resolved=m_r.tolist(), unresolved=m_u.tolist(), diff=diff.tolist(),
                    ci_lo=lo.tolist(), ci_hi=hi.tolist())

    return dict(
        turn=[int(t) for t in lay["turns"]],
        out_F=block(q_out),
        in_F=block(q_in),
        n_episodes=dict(resolved=int(len(res_idx)), unresolved=int(len(unr_idx))),
        n_boot=int(n_boot),
    )


# ---------------------------------------------------------------------------
# Branch contrast under three centering variants (placebo-safe version)
# ---------------------------------------------------------------------------

ALL_TURN_LABEL = "all_turn_centered (leaks: do not use for placebo)"


def center_by_baseline(
    X: np.ndarray, scenario_ids: np.ndarray, turn_idx: np.ndarray, baseline_turns: Sequence[int] = (0, 1)
) -> np.ndarray:
    """Subtract each episode's mean over its baseline turns only (default 0-1: pre-divergence,
    text-identical across branches).

    center_by_scenario subtracts the mean over ALL turns, which includes the branch-dependent
    turns 2-3, so a branch difference at turns 2-3 leaks into every turn (each row moves by minus
    a quarter of it), including the turn 0-1 placebo. The baseline mean is a function of turns 0-1
    only, so turns 0-1 stay exchangeable across branches.
    """
    sids, tix = np.asarray(scenario_ids), np.asarray(turn_idx)
    base = np.isin(tix, np.asarray(baseline_turns))
    episodes, ep_of_row = np.unique(sids, return_inverse=True)
    n_base = np.bincount(ep_of_row[base], minlength=len(episodes))
    if np.any(n_base == 0):
        raise ValueError("some episodes have no baseline-turn rows")
    sums = np.zeros((len(episodes), X.shape[1]), dtype=np.float64)
    np.add.at(sums, ep_of_row[base], X[base])
    means = (sums / n_base[:, None]).astype(X.dtype)
    return X - means[ep_of_row]


def fit_residual(xA: np.ndarray, xB: np.ndarray, pca_threshold: float = 0.95) -> Tuple[np.ndarray, int]:
    """pca_filter each side -> truncate to common k -> Procrustes. Returns (delta [n, k], k)."""
    xA_p, _ = pca_filter(xA, pca_threshold)
    xB_p, _ = pca_filter(xB, pca_threshold)
    k = min(xA_p.shape[1], xB_p.shape[1])
    _, delta = procrustes(xA_p[:, :k], xB_p[:, :k])
    return delta, k


def branch_contrast_variants(
    xA: np.ndarray,
    xB: np.ndarray,
    scenario_ids: np.ndarray,
    turn_idx: np.ndarray,
    unresolved: np.ndarray,
    r_F: int,
    pca_threshold: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
    baseline_turns: Sequence[int] = (0, 1),
    variants: Sequence[str] = ("baseline_centered", "uncentered", "all_turn_centered"),
) -> Dict[str, Dict]:
    """branch_contrast for each centering variant, each with its own fit
    (PCA -> Procrustes -> F_hat = min(r_F, k) smallest residual-eigenvalue directions).

    baseline_centered: center_by_baseline (turns 0-1); turns 0-1 are a clean placebo.
    uncentered:        raw activations (pooled fit).
    all_turn_centered: center_by_scenario, as in the paper / evaluate.py. Leaks turns 2-3 into
                       turns 0-1; kept for comparison only.
    """
    out: Dict[str, Dict] = {}
    for v in variants:
        if v == "baseline_centered":
            a = center_by_baseline(xA, scenario_ids, turn_idx, baseline_turns)
            b = center_by_baseline(xB, scenario_ids, turn_idx, baseline_turns)
            label = f"baseline_centered (episode mean of turns {list(baseline_turns)} subtracted)"
        elif v == "uncentered":
            a, b, label = xA, xB, "uncentered (pooled fit)"
        elif v == "all_turn_centered":
            a = center_by_scenario(xA, list(scenario_ids))
            b = center_by_scenario(xB, list(scenario_ids))
            label = ALL_TURN_LABEL
        else:
            raise ValueError(f"unknown variant {v!r}")
        delta, k = fit_residual(a, b, pca_threshold)
        del a, b
        r = int(min(r_F, k))
        bc = branch_contrast(delta, frame_basis(delta, r), scenario_ids, turn_idx, unresolved,
                             n_boot=n_boot, seed=seed)
        bc.update(label=label, k=int(k), r_F=r)
        out[v] = bc
    return out
