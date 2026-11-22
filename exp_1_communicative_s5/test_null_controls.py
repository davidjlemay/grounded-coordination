"""Unit tests for utils/null_controls.py (WP-A).

Run with `python -m pytest exp_1_communicative_s5/test_null_controls.py` from AgentAlignment/, or
without pytest: `python exp_1_communicative_s5/test_null_controls.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from utils.grounding_estimator import random_rotation_null  # noqa: E402
from utils.null_controls import (  # noqa: E402
    ALL_TURN_LABEL,
    branch_contrast,
    branch_contrast_variants,
    center_by_baseline,
    centered_projection,
    episode_permutation,
    episode_permutation_fn,
    frame_basis,
    null_samples,
    null_z,
    pairing_repeat_prob,
    parse_surface_cell,
    pr_null,
    row_permutation_fn,
    summarize_null,
)
from gen import procrustes  # noqa: E402

N_TURNS = 4


def _ids(n_ep: int, n_turns: int = N_TURNS):
    sids = np.repeat([f"ep_{i:04d}" for i in range(n_ep)], n_turns)
    turns = np.tile(np.arange(n_turns), n_ep)
    return sids, turns


def _observed_pr(xA_p, xB_p):
    from utils.grounding_estimator import participation_ratio
    _, delta = procrustes(xA_p, xB_p)
    return participation_ratio(delta.T @ delta / len(delta))


def _z(xA_p, xB_p, perm_fn, n_perms=60, seed=0):
    m, s = pr_null(xA_p, xB_p, perm_fn, n_perms, seed)
    return null_z(_observed_pr(xA_p, xB_p), m, s)


# ---------------------------------------------------------------------------
# (a) row-shuffle pr_null == random_rotation_null exactly
# ---------------------------------------------------------------------------

def test_a_row_null_matches_random_rotation_null_exactly():
    rng = np.random.default_rng(1)
    for dtype in (np.float64, np.float32):
        xA = rng.standard_normal((200, 7)).astype(dtype)
        xB = (xA @ np.linalg.qr(rng.standard_normal((7, 7)))[0] + 0.5 * rng.standard_normal((200, 7))).astype(dtype)
        for seed in (0, 3):
            ref = random_rotation_null(xA, xB, n_perms=25, seed=seed)
            got = pr_null(xA, xB, row_permutation_fn(len(xA)), n_perms=25, seed=seed)
            assert got == ref, (dtype, seed, got, ref)


def test_a_row_null_matches_on_centered_synthetic():
    from exp_1_communicative_s5.synthetic_generator import SyntheticSpec, generate
    ds = generate(SyntheticSpec(n_episodes=150, seed=2))
    xA_p, xB_p, _ = centered_projection(ds.xA, ds.xB, ds.scenario_ids)
    assert pr_null(xA_p, xB_p, row_permutation_fn(len(xA_p)), 30, 0) == random_rotation_null(xA_p, xB_p, 30, 0)


# ---------------------------------------------------------------------------
# (b) episode_permutation invariants
# ---------------------------------------------------------------------------

def _check_whole_episode(sids, turns, perm):
    # turn fixed
    assert np.array_equal(turns[perm], turns)
    # every turn of an episode maps to the same partner episode
    partner = {}
    for r in range(len(sids)):
        partner.setdefault(sids[r], set()).add(sids[perm[r]])
    assert all(len(v) == 1 for v in partner.values())
    return {k: next(iter(v)) for k, v in partner.items()}


def test_b_turn_fixed_no_self_pairing_bijection():
    sids, turns = _ids(37)
    # shuffle the row order: the function must not rely on layout
    order = np.random.default_rng(5).permutation(len(sids))
    sids, turns = sids[order], turns[order]
    for seed in range(20):
        perm, n_unp = episode_permutation(sids, turns, np.random.default_rng(seed))
        assert n_unp == 0
        partner = _check_whole_episode(sids, turns, perm)
        assert all(k != v for k, v in partner.items())
        assert len(set(perm.tolist())) == len(perm)  # bijection


def test_b_strata_respected_and_singletons_counted():
    n_ep = 40
    sids, turns = _ids(n_ep)
    ep_cell = np.array([f"c{i % 6}" for i in range(n_ep)], dtype=object)
    ep_cell[7] = "singleton_a"
    ep_cell[11] = "singleton_b"
    strata = np.repeat(ep_cell, N_TURNS)
    cell_of = dict(zip(sids, strata))
    for seed in range(20):
        perm, n_unp = episode_permutation(sids, turns, np.random.default_rng(seed), strata=strata)
        assert n_unp == 2
        partner = _check_whole_episode(sids, turns, perm)
        for ep, pj in partner.items():
            assert cell_of[ep] == cell_of[pj]
            if cell_of[ep].startswith("singleton"):
                assert pj == ep  # unpaired keep their own pairing
            else:
                assert pj != ep
        assert len(set(perm.tolist())) == len(perm)


def test_b_require_differ_respected_and_counted():
    n_ep = 60
    sids, turns = _ids(n_ep)
    rng = np.random.default_rng(0)
    ep_cell = np.array([f"c{i % 5}" for i in range(n_ep)], dtype=object)
    ep_branch = rng.random(n_ep) < 0.6
    # make cell c4 single-branch: all its episodes must be unpaired
    ep_branch[ep_cell == "c4"] = True
    # a singleton cell: unpaired
    ep_cell[0] = "solo"
    expected_unpaired = int((ep_cell == "c4").sum()) + 1
    strata, differ = np.repeat(ep_cell, N_TURNS), np.repeat(ep_branch, N_TURNS)
    cell_of, br_of = dict(zip(sids, strata)), dict(zip(sids, differ))
    for seed in range(20):
        perm, n_unp = episode_permutation(sids, turns, np.random.default_rng(seed),
                                          strata=strata, require_differ=differ)
        assert n_unp == expected_unpaired
        partner = _check_whole_episode(sids, turns, perm)
        n_self = 0
        for ep, pj in partner.items():
            assert cell_of[ep] == cell_of[pj]
            if pj == ep:
                n_self += 1
            else:
                assert br_of[ep] != br_of[pj]
        assert n_self == expected_unpaired


def test_b_require_differ_without_strata_and_balance():
    # 3 vs 7: each of the 3 is reused ceil/floor(7/3) times; the 3 get 3 distinct partners
    n_ep = 10
    sids, turns = _ids(n_ep)
    ep_b = np.array([True] * 3 + [False] * 7)
    differ = np.repeat(ep_b, N_TURNS)
    perm, n_unp = episode_permutation(sids, turns, np.random.default_rng(0), require_differ=differ)
    assert n_unp == 0
    partner = _check_whole_episode(sids, turns, perm)
    br = dict(zip(sids, differ))
    from collections import Counter
    use_by_false = Counter(partner[s] for s in partner if not br[s])
    assert sorted(use_by_false.values()) == [2, 2, 3]
    assert len({partner[s] for s in partner if br[s]}) == 3


def test_b_labels_must_be_constant_within_episode():
    sids, turns = _ids(5)
    bad = np.arange(len(sids)) % 2
    for kw in (dict(strata=bad), dict(require_differ=bad)):
        try:
            episode_permutation(sids, turns, np.random.default_rng(0), **kw)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kw}")


def test_b_fn_wrapper_reports_unpaired():
    sids, turns = _ids(9)
    strata = np.repeat(np.array(["a"] * 8 + ["b"]), N_TURNS)
    fn, n_unp = episode_permutation_fn(sids, turns, strata=strata)
    assert n_unp == 1
    assert np.array_equal(turns[fn(np.random.default_rng(3))], turns)


# ---------------------------------------------------------------------------
# Synthetic fixtures for (c)/(d)
# ---------------------------------------------------------------------------

def _gauss_episodes(n_ep, d, rng, *, frame_rank, turn_mean_rank, div_rank=2, div_scale=1.0,
                    noise=0.1, frame_scale=1.0, turn_scale=1.5):
    """Paired Gaussian activations, rows scenario-major turn-minor. Shaped like the paper's regime
    (and synthetic_generator): the correctly paired residual is low-dimensional, so mispairing
    ADDS residual dimensions and raises PR. (With an isotropic true residual the sign flips:
    mispairing adds a few large directions and LOWERS PR. PR is a shape statistic, not a
    magnitude one.)

    - turn means: mu(t) shared by both agents and all episodes, along Q_T  -> survives centering
    - frame:      s_{i,t} ~ N(0, frame_scale^2), episode- AND turn-specific, shared by A and B
                  of the same episode, along Q_F                          -> survives centering
    - divergence: agent-private e_{i,t} ~ N(0, div_scale^2) along Q_D (the I/O block)
    - small independent isotropic noise per agent.
    """
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    QT = Q[:, :turn_mean_rank]
    QF = Q[:, turn_mean_rank:turn_mean_rank + frame_rank]
    QD = Q[:, turn_mean_rank + frame_rank:turn_mean_rank + frame_rank + div_rank]
    # Turn means: orthonormal contrasts over the 4 turns (orthogonal to the all-ones vector, so
    # centering keeps them intact), scaled so each direction has per-row variance turn_scale^2.
    assert turn_mean_rank <= N_TURNS - 1
    C, _ = np.linalg.qr(np.c_[np.ones(N_TURNS), rng.standard_normal((N_TURNS, N_TURNS - 1))])
    mu = C[:, 1:1 + turn_mean_rank] * np.sqrt(N_TURNS) * turn_scale
    rows_A, rows_B = [], []
    for _ in range(n_ep):
        s = rng.standard_normal((N_TURNS, frame_rank)) * frame_scale
        eA = rng.standard_normal((N_TURNS, div_rank)) * div_scale
        eB = rng.standard_normal((N_TURNS, div_rank)) * div_scale
        shared = mu @ QT.T + s @ QF.T
        rows_A.append(shared + eA @ QD.T + noise * rng.standard_normal((N_TURNS, d)))
        rows_B.append(shared + eB @ QD.T + noise * rng.standard_normal((N_TURNS, d)))
    sids, turns = _ids(n_ep)
    return np.concatenate(rows_A), np.concatenate(rows_B), sids, turns


# ---------------------------------------------------------------------------
# (c) a real (episode-specific, within-episode-varying) frame survives the turn null
# ---------------------------------------------------------------------------

def test_c_turn_null_z_high_with_episode_frame():
    """Positive control ("episode_frame"): frame latent drawn independently per (episode, turn),
    shared by A and B, NO turn-dependent mean. Both nulls break it, so both z are high."""
    rng = np.random.default_rng(11)
    xA, xB, sids, turns = _gauss_episodes(300, 16, rng, frame_rank=3, turn_mean_rank=0)
    xA_p, xB_p, _ = centered_projection(xA, xB, sids)
    fn, n_unp = episode_permutation_fn(sids, turns)
    z_turn = _z(xA_p, xB_p, fn)
    z_row = _z(xA_p, xB_p, row_permutation_fn(len(sids)))
    assert n_unp == 0
    assert z_turn > 5, z_turn
    assert z_row > 5, z_row


def test_c_turn_null_z_high_with_episode_frame_plus_turn_means():
    """Same frame, plus shared per-turn means: the turn null still sees the frame."""
    rng = np.random.default_rng(11)
    xA, xB, sids, turns = _gauss_episodes(300, 16, rng, frame_rank=3, turn_mean_rank=2)
    xA_p, xB_p, _ = centered_projection(xA, xB, sids)
    fn, n_unp = episode_permutation_fn(sids, turns)
    z_turn = _z(xA_p, xB_p, fn)
    z_row = _z(xA_p, xB_p, row_permutation_fn(len(sids)))
    assert n_unp == 0
    assert z_turn > 5, z_turn
    assert z_row > 5, z_row


def test_generate_frame_is_shared_turn_structure():
    """frame = shared turn structure. Documents synthetic_generator.generate(): after centering, its only surviving frame
    component is g(t), a population-level turn offset identical across episodes (see its module
    docstring). That IS shared turn structure, so the turn null keeps it and z collapses while the
    row null z is high -- the same confound pattern as (d)."""
    from exp_1_communicative_s5.synthetic_generator import SyntheticSpec, generate
    ds = generate(SyntheticSpec(n_episodes=300, seed=0))
    sids = np.array(ds.scenario_ids)
    turns = np.array([e["turn_idx"] for e in ds.events_log])
    xA_p, xB_p, _ = centered_projection(ds.xA, ds.xB, sids)
    fn, _ = episode_permutation_fn(sids, turns)
    assert _z(xA_p, xB_p, row_permutation_fn(len(sids))) > 5
    assert abs(_z(xA_p, xB_p, fn)) < 3


# ---------------------------------------------------------------------------
# (d) NO frame, shared per-turn means: row null fooled, turn null not
# ---------------------------------------------------------------------------

def test_d_turn_means_only_row_null_high_turn_null_zero():
    """Both agents share only the per-turn means mu(t) (identical across episodes); within a turn,
    A_i and B_i are independent, so there is no frame. The row null breaks turn alignment and is
    fooled (z >> 2); the turn null keeps it and is calibrated (z ~ N(0,1) across data seeds)."""
    z_rows, z_turns = [], []
    for s in range(5):
        rng = np.random.default_rng(100 + s)
        xA, xB, sids, turns = _gauss_episodes(300, 16, rng, frame_rank=0, turn_mean_rank=3)
        xA_p, xB_p, _ = centered_projection(xA, xB, sids)
        z_rows.append(_z(xA_p, xB_p, row_permutation_fn(len(sids)), n_perms=100))
        fn, _ = episode_permutation_fn(sids, turns)
        z_turns.append(_z(xA_p, xB_p, fn, n_perms=100))
    assert min(z_rows) > 5, z_rows
    assert max(abs(z) for z in z_turns) < 3.5, z_turns
    assert abs(np.mean(z_turns)) < 1.5, z_turns


# ---------------------------------------------------------------------------
# Misc: surface parsing, branch contrast
# ---------------------------------------------------------------------------

def test_parse_surface_cell():
    bg = ("Two agents are collaborating on a retrieval task. The shared workspace contains exactly "
          "one bag: brown bag. Each agent also has a private area the other cannot see.")
    q = "Does the Follower know which specific item to place in the bin? Answer True or False."
    assert parse_surface_cell(bg, q) == ("bag", "brown", "place in the bin")


def test_branch_contrast_recovers_planted_difference():
    rng = np.random.default_rng(3)
    n_ep, k = 400, 6
    sids, turns = _ids(n_ep)
    unres_ep = rng.random(n_ep) < 0.4
    unres = np.repeat(unres_ep, N_TURNS)
    delta = rng.standard_normal((len(sids), k))
    # inflate the out-of-F part (last k-2 coords) for unresolved rows at turns 2,3 only
    boost = unres & (turns >= 2)
    delta[boost, 2:] *= 2.0
    delta[:, :2] *= 0.1  # F = first two coords (smallest variance)
    F_hat = frame_basis(delta, 2)
    bc = branch_contrast(delta, F_hat, sids, turns, unres, n_boot=500, seed=0)
    out = bc["out_F"]
    for t in (0, 1):
        assert out["ci_lo"][t] < 0 < out["ci_hi"][t]
    for t in (2, 3):
        assert out["ci_lo"][t] > 0
        assert abs(out["diff"][t] - 3 * (k - 2)) < 2.0  # E||.||^2: 4(k-2) - (k-2)
    assert bc["n_episodes"]["unresolved"] == int(unres_ep.sum())


# ---------------------------------------------------------------------------
# FIX 1: surface nulls -- variance with realistic cells; degeneracy flag
# ---------------------------------------------------------------------------

def _realistic_cells(n_ep, rng, cell_size=6, p_resolved=0.6):
    """~cell_size episodes per cell, branches drawn independently (so most cells hold both)."""
    ep_cell = np.array([f"cell{i // cell_size}" for i in rng.permutation(n_ep)], dtype=object)
    ep_res = rng.random(n_ep) < p_resolved
    return np.repeat(ep_cell, N_TURNS), np.repeat(ep_res, N_TURNS)


def test_fix1_surface_nulls_not_degenerate_without_surface_structure():
    """With no surface structure in the activations, a within-cell re-pairing is as bad as any
    re-pairing, so turn_surface's spread must be comparable to the turn null's. A tiny SD on real
    data is therefore a property of the data/cells (see pairing_repeat_prob), not of the sampler.
    Also checks the RNG advances across permutations (no two draws identical)."""
    # No shared turn means here: with them, the row null's SD is inflated by cross-turn mismatch
    # and even the plain turn null falls under 0.1 x row SD (see the report on the rule's scale).
    rng = np.random.default_rng(21)
    n_ep = 600
    xA, xB, sids, turns = _gauss_episodes(n_ep, 16, rng, frame_rank=3, turn_mean_rank=0)
    strata, resolved = _realistic_cells(n_ep, rng)
    xA_p, xB_p, _ = centered_projection(xA, xB, sids)
    row = null_samples(xA_p, xB_p, row_permutation_fn(len(sids)), 60, 0)
    row_std = float(np.std(row["pr"]))
    for kw in (dict(), dict(strata=strata), dict(strata=strata, require_differ=resolved)):
        fn, _ = episode_permutation_fn(sids, turns, **kw)
        s = null_samples(xA_p, xB_p, fn, 60, 0)
        summ = summarize_null(0.0, s["pr"], row_std)
        assert not summ["degenerate"], (kw.keys(), summ["std"], row_std)
        assert summ["z"] is not None
        assert len(set(np.round(s["pr"], 12))) == 60  # every permutation is a fresh draw
        r = np.random.default_rng(5)
        assert not np.array_equal(fn(r), fn(r))


def test_fix1_pairing_repeat_prob():
    n_ep = 600
    sids, turns = _ids(n_ep)
    strata, resolved = _realistic_cells(n_ep, np.random.default_rng(0))
    assert pairing_repeat_prob(sids, turns)["repeat_prob"] < 0.01
    ts = pairing_repeat_prob(sids, turns, strata=strata)["repeat_prob"]
    xb = pairing_repeat_prob(sids, turns, strata=strata, require_differ=resolved)["repeat_prob"]
    assert abs(ts - 0.2) < 1e-9  # cells of 6 -> 1/5
    assert xb > ts  # cross-branch pools are smaller still


def test_fix1_degenerate_flag_suppresses_z():
    s = summarize_null(1.0, [2.0, 2.001, 1.999, 2.0], ref_std=0.5)
    assert s["degenerate"] and s["z"] is None and s["z_raw"] > 100
    assert s["p_perm"] == 1 / 5 and s["null_min"] == 1.999 and s["null_max"] == 2.001
    s2 = summarize_null(1.0, [2.0, 2.5, 1.5, 2.0], ref_std=0.5)
    assert not s2["degenerate"] and s2["z"] == s2["z_raw"]


def test_null_samples_pr_matches_pr_null():
    rng = np.random.default_rng(4)
    xA = rng.standard_normal((120, 5)).astype(np.float32)
    xB = (xA + 0.3 * rng.standard_normal((120, 5))).astype(np.float32)
    s = null_samples(xA, xB, row_permutation_fn(120), 15, 2)
    assert (float(np.mean(s["pr"])), float(np.std(s["pr"]))) == random_rotation_null(xA, xB, 15, 2)


# ---------------------------------------------------------------------------
# FIX 2: branch-contrast placebo under the three centering variants
# ---------------------------------------------------------------------------

def _branch_late_only(n_ep, d, rng, shift=3.0):
    """Branches differ ONLY at turns 2-3: unresolved episodes get an A-only offset along u at
    turns 2-3 (plus extra A-only spread there). Turns 0-1 are identically distributed across
    branches."""
    xA, xB, sids, turns = _gauss_episodes(n_ep, d, rng, frame_rank=3, turn_mean_rank=2)
    unres_ep = rng.random(n_ep) < 0.4
    unres = np.repeat(unres_ep, N_TURNS)
    u = np.linalg.qr(rng.standard_normal((d, 2)))[0]
    late = unres & (turns >= 2)
    xA = xA.copy()
    xA[late] += shift * u[:, 0] + rng.standard_normal((late.sum(), 1)) * u[:, 1]
    return xA, xB, sids, turns, unres


def test_center_by_baseline_uses_turns_0_1_only():
    rng = np.random.default_rng(0)
    sids, turns = _ids(3)
    X = rng.standard_normal((12, 4))
    Y = center_by_baseline(X, sids, turns)
    for e in range(3):
        rows = slice(4 * e, 4 * e + 4)
        assert np.allclose(Y[rows], X[rows] - X[4 * e:4 * e + 2].mean(axis=0))


def test_fix2_baseline_placebo_clean_all_turn_leaks():
    rng = np.random.default_rng(8)
    xA, xB, sids, turns, unres = _branch_late_only(800, 16, rng)
    v = branch_contrast_variants(xA, xB, sids, turns, unres, r_F=3, n_boot=1000, seed=0)
    assert v["all_turn_centered"]["label"] == ALL_TURN_LABEL
    base, allt = v["baseline_centered"], v["all_turn_centered"]
    for t in (0, 1):
        for blk in ("out_F", "in_F"):
            b = base[blk]
            assert b["ci_lo"][t] <= 0 <= b["ci_hi"][t], ("baseline", blk, t, b["diff"][t], b["ci_lo"][t], b["ci_hi"][t])
        # all-turn centering moves unresolved turn-0/1 rows by -shift/2 along u: spurious difference
        a = allt["out_F"]
        assert a["ci_lo"][t] > 0, ("all_turn", t, a["diff"][t], a["ci_lo"][t])
    # the real effect at turns 2-3 is seen by the baseline variant
    for t in (2, 3):
        assert base["out_F"]["ci_lo"][t] > 0
    assert set(v) == {"baseline_centered", "uncentered", "all_turn_centered"}


if __name__ == "__main__":
    import inspect
    fails = 0
    for name, fn in sorted(inspect.getmembers(sys.modules[__name__], inspect.isfunction)):
        if name.startswith("test_"):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
