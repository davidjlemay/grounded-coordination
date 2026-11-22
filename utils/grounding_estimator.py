"""
Grounding estimator: orthogonal Procrustes alignment residual, participation ratio,
canonical-angle spectrum, and random-rotation null distribution.

Math from Appendix A §5.0 of grounded_other_models_proposal_v0.1.md.
Works at LLM hidden-state scale (d ~ 768–8192) by applying PCA first.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

# Reuse procrustes and canonical_correlations from gen.py (sibling module)
_AA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_AA))
from gen import procrustes, canonical_correlations  # noqa: E402


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def center_by_scenario(X: np.ndarray, scenario_ids: List[str]) -> np.ndarray:
    """Remove each episode's own mean, isolating within-episode (turn-to-turn) variation
    from cross-episode content variance -- the standard panel-data "within" transform.

    Motivated by utils.pr_trajectory.turn_subspace_validity: pooled PCA on raw activations
    is dominated by which-scenario-is-this content variance (different item/color/goal-verb
    surface content per scenario), starving the retained subspace of the turn/grounding-relevant
    structure H1/H2 actually target. Centering each row by its own scenario's mean (across that
    scenario's turns) removes the between-scenario component before PCA/Procrustes ever sees the
    data, so the retained subspace reflects turn dynamics rather than scenario identity.

    Note this also removes any *constant-across-turns* frame signal (a component that's aligned
    from turn 0 onward looks identical to pure scenario content under this transform) -- it
    isolates change, not baseline agreement. Compare against the uncentered analysis rather than
    reading either in isolation.
    """
    X_centered = np.empty_like(X)
    sids = np.asarray(scenario_ids)
    for sid in np.unique(sids):
        mask = sids == sid
        X_centered[mask] = X[mask] - X[mask].mean(axis=0, keepdims=True)
    return X_centered


# ---------------------------------------------------------------------------
# Core estimators
# ---------------------------------------------------------------------------

def pca_filter(X: np.ndarray, var_threshold: float = 0.95) -> Tuple[np.ndarray, int]:
    """Project X onto the top-k PCA components explaining var_threshold of variance.

    Returns (X_projected [n, k], k).  Suppresses the noise floor before Procrustes
    so that alignment is not dominated by high-d noise directions.
    """
    X_c = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X_c, full_matrices=False)
    cumvar = np.cumsum(s**2) / (s**2).sum()
    k = int(np.searchsorted(cumvar, var_threshold)) + 1
    k = max(k, 2)  # need at least 2 dimensions
    return U[:, :k] * s[:k], k


def participation_ratio(Sigma: np.ndarray) -> float:
    """PR = (tr Σ)² / tr(Σ²).  Soft effective dimensionality of the covariance."""
    if Sigma.ndim == 2:
        lambdas = np.linalg.eigvalsh(Sigma)
    else:
        lambdas = np.asarray(Sigma)
    lambdas = lambdas[lambdas > 0]
    if len(lambdas) == 0:
        return 0.0
    return float(lambdas.sum() ** 2 / (lambdas**2).sum())


def rank_at_tau(Sigma: np.ndarray, tau: float = 0.01) -> int:
    """Count eigenvalues of Sigma above tau.  Discrete algebraic bridge to hard-update."""
    if Sigma.ndim == 2:
        lambdas = np.linalg.eigvalsh(Sigma)
    else:
        lambdas = np.asarray(Sigma)
    return int((lambdas > tau).sum())


def random_rotation_null(
    xA: np.ndarray, xB: np.ndarray, n_perms: int = 500, seed: int = 0
) -> Tuple[float, float]:
    """Null distribution of PR under random permutation of the episode pairing.

    Shuffles the row correspondence between xA and xB, breaking the within-episode
    structural alignment (shared frame latent f_i) while preserving marginal distributions.
    A rotation null is degenerate when both agents share the same representational subspace
    (Procrustes undoes any rotation), so permutation is the correct null here.

    Returns (mean_PR_null, std_PR_null).  Observed PR significantly ABOVE the null means
    the actual pairing introduces less residual divergence than random — i.e., the agents are
    more aligned when properly paired than under random pairing.

    Note: for interpretability, we test PR_observed < PR_null (observed is *lower* than chance
    under random pairing), meaning the real pairing is better aligned.
    """
    rng = np.random.default_rng(seed)
    n = xA.shape[0]
    prs = []
    for _ in range(n_perms):
        perm = rng.permutation(n)
        _, delta = procrustes(xA[perm], xB)
        Sigma = delta.T @ delta / n
        prs.append(participation_ratio(Sigma))
    return float(np.mean(prs)), float(np.std(prs))


def canonical_corr_null(
    xA: np.ndarray, xB: np.ndarray, n_perms: int = 500, seed: int = 0, upper_quantile: float = 0.95
) -> Dict[str, np.ndarray]:
    """Per-rank null distribution of the canonical-correlation spectrum under random re-pairing.

    Same re-pairing device as random_rotation_null (breaks the shared frame latent while
    preserving marginals), but tracks the full ordered spectrum per permutation rather than
    just PR, so each rank of the observed spectrum gets its own chance-level threshold.

    This replaces picking a fixed cutoff (e.g. "canonical correlation >= 0.9") for what counts
    as frame-aligned: per Appendix A.3/A.7, the threshold for "canonical correlation ~= 1" should
    be an upper-tail quantile of the achievable-by-chance null at the given (n, k), not a constant.

    Returns dict with 'threshold' [k] (the upper_quantile per rank), 'mean' [k], 'std' [k].
    """
    rng = np.random.default_rng(seed)
    n = xA.shape[0]
    k = min(xA.shape[1], xB.shape[1])
    null_corrs = np.empty((n_perms, k))
    for i in range(n_perms):
        perm = rng.permutation(n)
        null_corrs[i] = canonical_correlations(xA[perm], xB, k=k)
    return dict(
        threshold=np.quantile(null_corrs, upper_quantile, axis=0),
        mean=null_corrs.mean(axis=0),
        std=null_corrs.std(axis=0),
    )


def frame_dim_from_null(canonical_corrs: np.ndarray, null_threshold: np.ndarray) -> int:
    """Count leading ranks whose observed canonical correlation clears its null threshold.

    Contiguous from the top (rank 0), matching Theorem 1's "F is the active subspace at
    canonical correlation ~= 1" — the frame block is the leading run of aligned directions,
    not just any component that happens to clear the bar in isolation.

    Note this answers "distinguishable from chance", not "close to 1 in magnitude" -- with
    n_samples >> k (as in the LLM-probe regime here), even weak alignment easily clears a
    permutation null, so this alone will not recover a visual elbow. Combine with
    elbow_rank() (below) for the magnitude criterion Theorem 1's "~= 1" actually asks for.
    """
    above = canonical_corrs > null_threshold
    r_F = 0
    for a in above:
        if not a:
            break
        r_F += 1
    return r_F


def _bootstrap_indices(
    n: int, scenario_ids: Optional[List[str]], rng: np.random.Generator
) -> np.ndarray:
    """One resampling-with-replacement draw of row indices.

    If scenario_ids is given, resamples at the *scenario* level (draws scenario ids with
    replacement, takes all of each drawn scenario's rows) -- the correct unit for a bootstrap
    here, since rows from the same episode are not independent (they share the episode's frame
    latent). Falls back to plain row-level resampling when no grouping is available.
    """
    if scenario_ids is None:
        return rng.integers(0, n, size=n)
    sids = np.asarray(scenario_ids)
    unique = np.unique(sids)
    drawn = rng.choice(unique, size=len(unique), replace=True)
    idx = np.concatenate([np.flatnonzero(sids == s) for s in drawn])
    return idx


def bootstrap_canonical_corrs(
    xA_p: np.ndarray,
    xB_p: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
    scenario_ids: Optional[List[str]] = None,
) -> Dict[str, np.ndarray]:
    """Bootstrap CI (2.5/97.5 pct) per rank of the canonical-correlation spectrum.

    Answers "how much would this component's correlation move under resampling" -- distinct
    from canonical_corr_null (which asks "how high would it be under a wrong pairing").
    """
    rng = np.random.default_rng(seed)
    n = xA_p.shape[0]
    k = min(xA_p.shape[1], xB_p.shape[1])
    boot = np.empty((n_boot, k))
    for i in range(n_boot):
        idx = _bootstrap_indices(n, scenario_ids, rng)
        boot[i] = canonical_correlations(xA_p[idx], xB_p[idx], k=k)
    return dict(
        lo=np.percentile(boot, 2.5, axis=0),
        hi=np.percentile(boot, 97.5, axis=0),
        std=boot.std(axis=0),
    )


def bootstrap_pr(
    xA_p: np.ndarray,
    xB_p: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
    scenario_ids: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Bootstrap CI (2.5/97.5 pct) for PR, refitting Procrustes on each resample."""
    rng = np.random.default_rng(seed)
    n = xA_p.shape[0]
    prs = []
    for _ in range(n_boot):
        idx = _bootstrap_indices(n, scenario_ids, rng)
        _, delta = procrustes(xA_p[idx], xB_p[idx])
        Sigma = delta.T @ delta / len(idx)
        prs.append(participation_ratio(Sigma))
    return dict(
        lo=float(np.percentile(prs, 2.5)),
        hi=float(np.percentile(prs, 97.5)),
        std=float(np.std(prs)),
    )


def elbow_rank(values: np.ndarray) -> int:
    """Kneedle-style elbow index (Satopaa et al. 2011) on a descending curve.

    Finds the point of maximum perpendicular distance from the chord connecting the first
    and last points of the (min-max normalized) curve, and returns how many leading
    components sit at-or-before that knee. This is the magnitude-based counterpart to
    frame_dim_from_null: it locates where the spectrum actually drops off, rather than
    where it stops being statistically distinguishable from chance.
    """
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n <= 2:
        return n
    x = np.arange(n) / (n - 1)
    span = v.max() - v.min()
    y = (v - v.min()) / span if span > 0 else np.zeros_like(v)
    x1, y1, x2, y2 = x[0], y[0], x[-1], y[-1]
    num = np.abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1)
    den = float(np.hypot(y2 - y1, x2 - x1)) or 1.0
    dist = num / den
    return int(np.argmax(dist)) + 1


def elbow_rank_ascending(values: np.ndarray) -> int:
    """elbow_rank for a curve sorted ASCENDING (e.g. np.linalg.eigvalsh/eigh output), where
    "frame" = the leading run of SMALL values before the blow-up. elbow_rank itself assumes a
    descending curve (leading = large values before the drop), so this reverses the input,
    finds the knee on the descending view, and converts the resulting large-value leading-count
    back into a small-value leading-count. Calling elbow_rank directly on ascending values
    silently overestimates the count (it reads the curve backwards).

    n <= 2 is elbow_rank's own "too few points for a knee, count everything" shortcut (returns
    n unconditionally, regardless of curve direction) -- deferring to n - elbow_rank(reversed)
    here would silently invert that to "count nothing" (n - n = 0), so it's special-cased to
    match elbow_rank's own conservative default instead.
    """
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n <= 2:
        return n
    return n - elbow_rank(v[::-1])


# ---------------------------------------------------------------------------
# Alignment residual and event-conditioned statistics
# ---------------------------------------------------------------------------

def compute_alignment_residual(
    xA: np.ndarray,
    xB: np.ndarray,
    pca_threshold: float = 0.95,
    tau: float = 0.01,
) -> Dict:
    """Full alignment pipeline: PCA → Procrustes → residual statistics.

    xA, xB: [n_samples, d_model] activation arrays (same pairing order).
    Returns dict with keys: R, delta, Sigma, PR, rank_tau, canonical_corrs, eigvals, k.
    """
    xA_p, k = pca_filter(xA, pca_threshold)
    xB_p, _ = pca_filter(xB, pca_threshold)
    # Align to same number of components
    k = min(xA_p.shape[1], xB_p.shape[1])
    xA_p, xB_p = xA_p[:, :k], xB_p[:, :k]

    R, delta = procrustes(xA_p, xB_p)
    n = delta.shape[0]
    Sigma = delta.T @ delta / n
    eigvals = np.linalg.eigvalsh(Sigma)

    return dict(
        R=R,
        delta=delta,
        Sigma=Sigma,
        PR=participation_ratio(eigvals),
        rank_tau=rank_at_tau(eigvals, tau),
        canonical_corrs=canonical_correlations(xA_p, xB_p),
        eigvals=eigvals,
        k=k,
    )


def compute_event_conditioned_stats(
    xA: np.ndarray,
    xB: np.ndarray,
    delta: np.ndarray,
    event_labels: List[str],
) -> Dict[str, Dict]:
    """C_e = E[xA xB^T | e]  and  M_e = E[δ δ^T | e]  per event class.

    Implements the conditioning sets from Appendix A.2.
    """
    labels = np.array(event_labels)
    result: Dict[str, Dict] = {}
    for etype in ("agree", "disagree", "resolve", "null"):
        mask = labels == etype
        n_e = mask.sum()
        if n_e < 2:
            result[etype] = dict(C_e=None, M_e=None, n=int(n_e), canonical_corrs_e=None)
            continue
        xA_e, xB_e, delta_e = xA[mask], xB[mask], delta[mask]
        C_e = xA_e.T @ xB_e / n_e
        M_e = delta_e.T @ delta_e / n_e
        result[etype] = dict(
            C_e=C_e,
            M_e=M_e,
            n=int(n_e),
            canonical_corrs_e=canonical_correlations(xA_e, xB_e),
        )
    return result


# ---------------------------------------------------------------------------
# Master entry points
# ---------------------------------------------------------------------------

def grounding_metrics_from_activations(
    xA: np.ndarray,
    xB: np.ndarray,
    event_labels: List[str],
    tau: float = 0.01,
    pca_threshold: float = 0.95,
    null_perms: int = 500,
    null_seed: int = 0,
    scenario_ids: Optional[List[str]] = None,
    n_boot: int = 200,
) -> Dict:
    """Compute all grounding metrics from paired LLM activations.

    xA, xB: [n_samples, d_model]; event_labels: [n_samples] string labels.
    scenario_ids: optional [n_samples] episode ids, used as the resampling unit for bootstrap
    CIs (rows from the same episode aren't independent); falls back to row-level bootstrap
    if omitted.
    Returns flat dict suitable for logging / checkpoint saving.
    """
    res = compute_alignment_residual(xA, xB, pca_threshold, tau)
    # Event-conditioned stats on the PCA-projected, Procrustes-aligned residual
    k = res["k"]
    xA_p = pca_filter(xA, pca_threshold)[0][:, :k]
    xB_p = pca_filter(xB, pca_threshold)[0][:, :k]
    event_stats = compute_event_conditioned_stats(xA_p, xB_p, res["delta"], event_labels)

    null_mean, null_std = random_rotation_null(xA_p, xB_p, null_perms, null_seed)

    # Frame dimension r_F: two complementary, data-driven criteria replace a fixed "corr >= 0.9"
    # cutoff (Appendix A.3/A.7). frame_dim_significant answers "distinguishable from chance"
    # (permutation null, on canonical correlations). frame_dim_elbow answers "small residual
    # magnitude, before the blow-up" -- kneedle on the *raw Procrustes residual eigenvalues*
    # (ascending; Theorem 1's own "smallest eigenvalue = frame" quantity), not on the canonical
    # correlations. Correlation is whitened/scale-free (QR-then-SVD), so a nearly-flat
    # correlation spectrum can still sit on top of a highly skewed magnitude spectrum -- e.g. one
    # observed case had correlations 0.999/0.997/0.993 (looks flat, ambiguous elbow) over raw
    # residual eigenvalues 0.98/5.30/40.25 (98.5:1 spread, an unambiguous cliff at rank 2). Magnitude
    # is what the alignment-residual estimator (PR, Sigma) is built on elsewhere in this module, so
    # using it here too keeps frame_dim consistent with the rest of the pipeline (incl. em_bootstrap's
    # F_hat, which is also identified from smallest-residual-eigenvalue reasoning, not correlation).
    # r_F is the intersection of both criteria -- a component must be both significant and
    # pre-elbow-by-magnitude to count as frame.
    cc_null = canonical_corr_null(xA_p, xB_p, n_perms=null_perms, seed=null_seed)
    frame_dim_significant = frame_dim_from_null(res["canonical_corrs"], cc_null["threshold"])
    frame_dim_elbow = elbow_rank_ascending(res["eigvals"])
    frame_dim_elbow_corr = elbow_rank(res["canonical_corrs"])  # correlation-based; kept for comparison only
    frame_dim = min(frame_dim_significant, frame_dim_elbow)

    # Sampling uncertainty on the two headline readouts, resampled at the episode level.
    cc_boot = bootstrap_canonical_corrs(xA_p, xB_p, n_boot=n_boot, seed=null_seed, scenario_ids=scenario_ids)
    pr_boot = bootstrap_pr(xA_p, xB_p, n_boot=n_boot, seed=null_seed, scenario_ids=scenario_ids)

    return dict(
        PR=res["PR"],
        rank_tau=res["rank_tau"],
        k=res["k"],
        canonical_corrs=res["canonical_corrs"].tolist(),
        eigvals=res["eigvals"].tolist(),
        null_mean=null_mean,
        null_std=null_std,
        pr_significant=res["PR"] < null_mean - 2 * null_std,  # actual pairing better aligned than random
        canonical_corr_null_threshold=cc_null["threshold"].tolist(),
        canonical_corr_null_mean=cc_null["mean"].tolist(),
        frame_dim=frame_dim,  # r_F = min(frame_dim_significant, frame_dim_elbow); replaces fixed 0.9 cutoff
        frame_dim_significant=frame_dim_significant,
        frame_dim_elbow=frame_dim_elbow,  # magnitude-based (raw residual eigenvalues)
        frame_dim_elbow_corr=frame_dim_elbow_corr,  # correlation-based, for comparison only
        canonical_corrs_ci_lo=cc_boot["lo"].tolist(),
        canonical_corrs_ci_hi=cc_boot["hi"].tolist(),
        PR_ci_lo=pr_boot["lo"],
        PR_ci_hi=pr_boot["hi"],
        event_stats={k: {sk: (v.tolist() if isinstance(v, np.ndarray) else v)
                          for sk, v in vd.items() if sk not in ("C_e", "M_e")}
                     for k, vd in event_stats.items()},
        event_counts={k: int(vd["n"]) for k, vd in event_stats.items()},
    )


def grounding_metrics_all_layers(
    xA_layers: Dict[int, np.ndarray],
    xB_layers: Dict[int, np.ndarray],
    event_labels: List[str],
    tau: float = 0.01,
    pca_threshold: float = 0.95,
) -> Dict[int, Dict]:
    """Run grounding_metrics_from_activations across all captured transformer layers.

    xA_layers, xB_layers: {layer_idx: [n_samples, d_model]}.
    Returns {layer_idx: metrics_dict} for per-layer analysis (find which layer shows clearest F/I/O).
    """
    result: Dict[int, Dict] = {}
    for layer_idx in sorted(xA_layers):
        if layer_idx not in xB_layers:
            continue
        result[layer_idx] = grounding_metrics_from_activations(
            xA_layers[layer_idx],
            xB_layers[layer_idx],
            event_labels,
            tau=tau,
            pca_threshold=pca_threshold,
            null_perms=200,  # fewer perms per layer for speed
        )
    return result
