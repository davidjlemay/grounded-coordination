"""
Refined F identification: the cross-condition-invariant core, rather than the pooled
elbow selection.

Motivation (docs/mirror_task_factorial_redesign_summary.md SS10-11): splitting the pooled
fit by `resolved` and computing principal angles between the two independently-fit frames
gave [3.4, 5.4, 41.9] degrees -- two dimensions essentially frozen, one that moves nearly
halfway to a random-subspace baseline (~88 deg). That means the pooled elbow's r_F (3-4
dimensions, smallest residual eigenvalues) is not homogeneous: most of it is a genuine,
resolution-independent core (real F), but at least one direction has low residual only
because both agents represent resolution status *consistently with each other* -- which
reads as "aligned" under the naive smallest-eigenvalue selection, but is tracking grounding
state, which the framework assigns to I/O, not F.

This module re-derives F as the intersection: directions with small principal angle
specifically across the `resolved` split (the one factor that's supposed to distinguish
frame from grounding-state, unlike mechanism/goal_verb/confident which don't bear directly
on grounding outcome), computed within ONE shared pooled PCA coordinate system so the
per-condition fits and the pooled residual are directly comparable without a cross-basis
remapping step (unlike cross_mechanism_transfer.py's principal_angles_between_frames,
which maps back through each condition's own separately-fit PCA basis into the original
d_model space -- fine for comparing two conditions to each other, but adds an unnecessary
remapping step when we specifically want the result to live in the SAME space as the
pooled residual it will be tested against).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from gen import procrustes  # noqa: E402
from .cross_mechanism_transfer import _pca_fit, _pca_transform
from .grounding_estimator import elbow_rank_ascending, participation_ratio


def fit_pooled_basis(xA: np.ndarray, xB: np.ndarray, pca_threshold: float = 0.95) -> Dict:
    """Fit ONE PCA basis + Procrustes rotation on the full pooled set. Everything downstream
    (condition-specific fits, the invariant core, the significance test) reuses this same
    basis so all quantities live in one consistent k-dim coordinate space."""
    meanA, VtA, kA = _pca_fit(xA, pca_threshold)
    meanB, VtB, kB = _pca_fit(xB, pca_threshold)
    k = min(kA, kB)
    VtA, VtB = VtA[:k], VtB[:k]
    xA_p = _pca_transform(xA, meanA, VtA)
    xB_p = _pca_transform(xB, meanB, VtB)
    R, delta = procrustes(xA_p, xB_p)
    Sigma = delta.T @ delta / delta.shape[0]
    return dict(meanA=meanA, VtA=VtA, meanB=meanB, VtB=VtB, k=k, R=R,
                xA_p=xA_p, xB_p=xB_p, delta=delta, Sigma=Sigma)


def fit_condition_in_shared_basis(pooled: Dict, mask: np.ndarray) -> Dict:
    """Fit a separate Procrustes rotation + residual eigendecomposition for one condition's
    rows, using the POOLED PCA projection already computed in fit_pooled_basis (no refitting
    of the PCA basis itself) -- so eigvecs here live in the same k-dim space as pooled['Sigma'].
    """
    xA_p, xB_p = pooled["xA_p"][mask], pooled["xB_p"][mask]
    R, delta = procrustes(xA_p, xB_p)
    n = delta.shape[0]
    Sigma = delta.T @ delta / n
    eigvals, eigvecs = np.linalg.eigh(Sigma)  # ascending
    r_F = elbow_rank_ascending(eigvals)
    return dict(R=R, eigvals=eigvals, eigvecs=eigvecs, r_F=r_F, n=n,
                PR=participation_ratio(eigvals))


def principal_angles_shared(fit_A: Dict, fit_B: Dict) -> Dict:
    """Principal angles between two conditions' F_hat, both already expressed in the SAME
    shared pooled k-dim space (fit_condition_in_shared_basis) -- no remapping through a
    per-condition PCA basis needed, unlike cross_mechanism_transfer.principal_angles_between_frames.
    """
    F_A, F_B = fit_A["eigvecs"][:, :fit_A["r_F"]], fit_B["eigvecs"][:, :fit_B["r_F"]]
    s = np.clip(np.linalg.svd(F_A.T @ F_B, compute_uv=False), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(s))
    return dict(angles_deg=angles_deg.tolist(), mean_angle_deg=float(angles_deg.mean()),
                r_A=fit_A["r_F"], r_B=fit_B["r_F"])


def _as_basis(x) -> np.ndarray:
    """Accepts either a fit_condition_in_shared_basis dict or an already-computed raw
    orthonormal basis array [k, r], returning the raw array either way -- lets
    invariant_core_basis chain across more than 2 conditions by feeding one step's core_basis
    output back in as one side of the next pairwise comparison (see invariant_core_basis_nway).
    """
    if isinstance(x, dict):
        return x["eigvecs"][:, :x["r_F"]]
    return x


def invariant_core_basis(
    fit_A, fit_B, angle_threshold_deg: float = 20.0
) -> Dict:
    """Canonical vectors between fit_A's and fit_B's F_hat (both in the same shared k-dim
    space -- no remapping needed), keeping only components with principal angle below
    threshold. Returns the core basis (k x r_core, from fit_A's side) and per-component
    angles for ALL compared components (not just kept ones), for transparency.

    fit_A/fit_B: each either a fit_condition_in_shared_basis dict, or a raw orthonormal basis
    array [k, r] (e.g. a previous call's core_basis, for chaining -- see
    invariant_core_basis_nway).
    """
    F_A, F_B = _as_basis(fit_A), _as_basis(fit_B)
    # svd(F_A.T @ F_B) on a (r_A x r_B) matrix returns U as (r_A x r_A) and s/Vt sized by
    # min(r_A, r_B) -- when r_A != r_B (routine whenever the two conditions' independently
    # elbow-selected r_F differ, e.g. resolved=True vs resolved=False), angles_deg/keep have
    # length min(r_A, r_B) while U has r_A columns, so `U[:, keep]` misaligns. Only the first
    # min(r_A, r_B) columns of U correspond to the singular values in s, so slice to that first.
    U, s, Vt = np.linalg.svd(F_A.T @ F_B)
    s = np.clip(s, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(s))
    keep = angles_deg < angle_threshold_deg
    core_A = F_A @ U[:, :len(keep)][:, keep]  # [k, r_core], orthonormal columns
    return dict(core_basis=core_A, angles_deg=angles_deg.tolist(), r_core=int(keep.sum()))


def invariant_core_basis_nway(
    fits: List[Dict], angle_threshold_deg: float = 20.0
) -> Dict:
    """N-way generalization of invariant_core_basis to more than 2 conditions -- e.g. the
    agree/disagree/resolve three-way final-turn branch split that leaves the pairwise (SVD of
    F_A.T @ F_B) method inapplicable on its own, since that construction is specific to exactly
    two subspaces.

    Sequential pairwise chaining: core = invariant_core_basis(fits[0], fits[1]); core =
    invariant_core_basis(core, fits[2]); ... reusing the already-validated pairwise
    construction at every step, rather than a from-scratch N-way formula. This was NOT the
    first implementation tried here -- an earlier version used the eigenvectors of the
    conditions' averaged projection matrix M = (1/N) sum_i F_i F_i^T as candidate directions,
    which is a legitimate-looking construction (a direction shared by every condition IS an
    eigenvalue-1 eigenvector of M) but turned out to be silently WRONG for the actual
    keep/reject decision: verified analytically and numerically that for N=2, an eigenvector of
    M corresponds to the ANGLE BISECTOR of the two conditions' true matched canonical vectors,
    and that bisector's angle to EACH subspace individually is only ~half the true canonical
    angle between them (e.g. a real 21.7 degree canonical angle -- correctly rejected by the
    pairwise method at threshold 20 -- showed up as 10.85 degrees under the averaged-projector
    method, i.e. spuriously kept). That would have silently doubled the *effective*
    angle_threshold_deg for every N>2 run. Chaining avoids this because
    invariant_core_basis's `core_A = F_A @ U[:, keep]` output is, by construction, a genuine
    linear combination of the FIRST subspace's own basis vectors -- it lies exactly within that
    subspace already, so its angle to the SECOND subspace is the real canonical angle, not a
    bisector artifact -- and chaining just repeats this same trustworthy step against each
    additional condition in turn.

    Order-dependence is the honest cost of chaining instead of a from-scratch symmetric
    construction: a direction shared by only some conditions could in principle pass or fail
    depending on which condition it's tested against first. This does NOT affect genuinely
    N-way-shared directions (angle ~0 to every condition, survives every step regardless of
    order) -- verified this still recovers a known 3-way-shared synthetic ground truth exactly.
    It can affect borderline directions right at angle_threshold_deg; not resolved here, and
    worth keeping in mind when r_core sits right at a threshold-sensitive boundary.

    fits: list of >= 2 fit_condition_in_shared_basis results (one per branch/condition), all in
    the same pooled k-dim space.
    """
    if len(fits) < 2:
        raise ValueError(f"invariant_core_basis_nway needs >= 2 conditions, got {len(fits)}")

    core = fits[0]
    step_angles_deg = []
    for nxt in fits[1:]:
        step = invariant_core_basis(core, nxt, angle_threshold_deg=angle_threshold_deg)
        step_angles_deg.append(step["angles_deg"])
        core = step["core_basis"]
        if core.shape[1] == 0:
            break

    return dict(
        core_basis=core,
        r_core=core.shape[1],
        n_conditions=len(fits),
        # angles from each chaining step, in order (fits[0] vs fits[1], then running-core vs
        # fits[2], etc.) -- the LAST entry's angles are the true canonical angles of the final
        # kept directions against the last-compared condition specifically, not against every
        # earlier condition (those were already filtered out at their own step if too large).
        step_angles_deg=step_angles_deg,
        final_step_angles_deg=step_angles_deg[-1] if step_angles_deg else [],
    )


def test_core_significance(
    pooled: Dict, core_basis: np.ndarray, n_perms: int = 500, seed: int = 0
) -> Dict:
    """Is the pooled residual, projected onto the invariant-core basis, better aligned
    (lower trace) than a random re-pairing of the SAME pooled data projected onto the SAME
    basis? Magnitude (trace), not PR, is the right readout here -- same reasoning as H2's
    magnitude-vs-PR argument (see main.tex S3.3): with a small, fixed r_core, PR is not a
    meaningful concentration statistic, but trace directly answers "is this specific
    subspace genuinely low-residual" against a proper permutation null.
    """
    if core_basis.shape[1] == 0:
        return dict(
            r_core=0, trace_observed=0.0, null_mean=float("nan"), null_std=float("nan"),
            significant=False, per_dim_observed=float("nan"),
            r_F_pooled_unrefined=0, trace_pooled_unrefined=float("nan"),
            per_dim_pooled_unrefined=float("nan"),
            reason="no invariant core found (no principal angle below angle_threshold_deg)",
        )

    proj = pooled["delta"] @ core_basis  # [n, r_core]
    trace_obs = float((proj**2).sum(axis=1).mean())

    rng = np.random.default_rng(seed)
    xA_p, xB_p, R = pooled["xA_p"], pooled["xB_p"], pooled["R"]
    n = xA_p.shape[0]
    null_traces = []
    for _ in range(n_perms):
        perm = rng.permutation(n)
        d = (R @ xA_p[perm].T).T - xB_p
        proj_null = d @ core_basis
        null_traces.append(float((proj_null**2).sum(axis=1).mean()))
    null_mean, null_std = float(np.mean(null_traces)), float(np.std(null_traces))

    # for comparison: same test restricted to the ORIGINAL pooled elbow's r_F smallest-
    # eigenvalue directions (unrefined), to show whether the core is tighter.
    pooled_eigvals, pooled_eigvecs = np.linalg.eigh(pooled["Sigma"])
    r_F_pooled = elbow_rank_ascending(pooled_eigvals)
    F_pooled = pooled_eigvecs[:, :r_F_pooled]
    proj_pooled = pooled["delta"] @ F_pooled
    trace_pooled_rF = float((proj_pooled**2).sum(axis=1).mean())

    return dict(
        r_core=core_basis.shape[1],
        trace_observed=trace_obs,
        null_mean=null_mean, null_std=null_std,
        significant=bool(trace_obs < null_mean - 2 * null_std),
        per_dim_observed=trace_obs / core_basis.shape[1],
        r_F_pooled_unrefined=r_F_pooled,
        trace_pooled_unrefined=trace_pooled_rF,
        per_dim_pooled_unrefined=trace_pooled_rF / r_F_pooled,
    )
