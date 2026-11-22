"""
Cross-mechanism transfer test for the frame subspace F.

Motivation: pooling privileged_ground and director_error together (mirror_task_generator_v2
dataset) inflates the pooled/centered PCA dimensionality (k) and dilutes PR below
significance in both configs (see docs/mirror_task_factorial_redesign_summary.md and the
run at results/google_gemma-2-2b-it_10592088). Within-episode centering removes each
episode's own across-turn mean but does nothing about mechanism, which changes the *shape*
of turns 0-2 (director_error's turn 0 literally names a nonexistent color; privileged_
ground's doesn't), not just their level -- a second source of cross-episode content
variance the existing preprocessing was never built to remove.

Rather than forcing one pooled fit to reach significance under maximal heterogeneity,
this module asks the more informative question directly: is F actually invariant across
the two mechanisms? Two complementary tests:

1. fit_mechanism_frame: run the standard centered PCA -> Procrustes -> residual-eigendecomp
   pipeline independently on each mechanism's own rows (same machinery as
   grounding_estimator.compute_alignment_residual, but also returns the PCA basis so the
   fit can be reapplied to held-out data).
2. principal_angles_between_frames: map each mechanism's F_hat (its r_F smallest-residual-
   eigenvalue eigenvectors) back into the original d_model activation space and compute
   principal angles between the two subspaces -- do the two independently-fit frames point
   in the same directions, not just have similar summary statistics?
3. held_out_transfer: apply mechanism A's PCA basis + fixed Procrustes rotation (fit only
   on A) to mechanism B's centered activations, without refitting anything on B. Test
   whether B's real agent pairing is still better aligned under A's externally-fixed
   transform than a random re-pairing of B's own rows -- the direct operational transfer
   test, complementary to the geometric principal-angle comparison.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .grounding_estimator import (
    center_by_scenario,
    elbow_rank,
    participation_ratio,
)
from gen import procrustes  # noqa: E402  (sibling module, same import path grounding_estimator.py uses)


def _pca_fit(X: np.ndarray, var_threshold: float = 0.95) -> Tuple[np.ndarray, np.ndarray, int]:
    """Like grounding_estimator.pca_filter, but also returns the basis (mean, Vt_k) so the
    same projection can be reapplied to held-out data. Returns (mean, Vt_k [k, d], k)."""
    mean = X.mean(axis=0)
    X_c = X - mean
    U, s, Vt = np.linalg.svd(X_c, full_matrices=False)
    cumvar = np.cumsum(s**2) / (s**2).sum()
    k = int(np.searchsorted(cumvar, var_threshold)) + 1
    k = max(k, 2)
    return mean, Vt[:k], k


def _pca_transform(X: np.ndarray, mean: np.ndarray, Vt_k: np.ndarray) -> np.ndarray:
    return (X - mean) @ Vt_k.T


def fit_mechanism_frame(xA: np.ndarray, xB: np.ndarray, pca_threshold: float = 0.95) -> Dict:
    """Full alignment pipeline fit on one mechanism's own (already scenario-centered) rows.

    Returns basis (meanA, VtA, meanB, VtB), rotation R, residual eigendecomposition, and
    F_hat (the r_F eigenvectors of smallest residual eigenvalue, in xB's k-dim PCA space --
    ascending eigh order means F_hat = eigvecs[:, :r_F]).
    """
    meanA, VtA, kA = _pca_fit(xA, pca_threshold)
    meanB, VtB, kB = _pca_fit(xB, pca_threshold)
    k = min(kA, kB)
    VtA, VtB = VtA[:k], VtB[:k]
    xA_p = _pca_transform(xA, meanA, VtA)
    xB_p = _pca_transform(xB, meanB, VtB)

    R, delta = procrustes(xA_p, xB_p)
    n = delta.shape[0]
    Sigma = delta.T @ delta / n
    eigvals, eigvecs = np.linalg.eigh(Sigma)  # ascending
    r_F = elbow_rank(eigvals)
    F_hat = eigvecs[:, :r_F]  # [k, r_F], columns orthonormal, smallest-eigval first

    return dict(
        meanA=meanA, VtA=VtA, meanB=meanB, VtB=VtB, k=k, R=R,
        eigvals=eigvals, r_F=r_F, F_hat=F_hat,
        PR=participation_ratio(eigvals), n=n,
    )


def _map_to_original_space(F_hat: np.ndarray, Vt: np.ndarray) -> np.ndarray:
    """F_hat [k, r] in PCA coords -> [d, r] in original activation space. Vt.T @ F_hat has
    orthonormal columns because Vt has orthonormal rows and F_hat has orthonormal columns."""
    return Vt.T @ F_hat


def principal_angles_between_frames(fit_A: Dict, fit_B: Dict) -> Dict:
    """Principal angles (degrees) between the two mechanisms' F_hat subspaces, mapped back
    into the shared d_model-dimensional original activation space (xB's space in both fits,
    since F_hat lives in xB's PCA-projected coordinates under this module's Procrustes
    convention -- see gen.procrustes)."""
    F_full_A = _map_to_original_space(fit_A["F_hat"], fit_A["VtB"])
    F_full_B = _map_to_original_space(fit_B["F_hat"], fit_B["VtB"])
    s = np.linalg.svd(F_full_A.T @ F_full_B, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(s))
    return dict(
        cosines=s.tolist(),
        angles_deg=angles_deg.tolist(),
        mean_angle_deg=float(angles_deg.mean()),
        max_angle_deg=float(angles_deg.max()),
        r_A=fit_A["r_F"], r_B=fit_B["r_F"],
    )


def random_subspace_angle_reference(d: int, r_A: int, r_B: int, n_reps: int = 200, seed: int = 0) -> Dict:
    """Expected principal-angle spectrum between two INDEPENDENT random r-dim subspaces of
    R^d -- the chance baseline principal_angles_between_frames should clear."""
    rng = np.random.default_rng(seed)
    mean_angles = []
    for _ in range(n_reps):
        A = np.linalg.qr(rng.standard_normal((d, r_A)))[0]
        B = np.linalg.qr(rng.standard_normal((d, r_B)))[0]
        s = np.clip(np.linalg.svd(A.T @ B, compute_uv=False), -1.0, 1.0)
        mean_angles.append(np.degrees(np.arccos(s)).mean())
    return dict(mean=float(np.mean(mean_angles)), std=float(np.std(mean_angles)))


def held_out_transfer(
    xA_train: np.ndarray, xB_train: np.ndarray,
    xA_test: np.ndarray, xB_test: np.ndarray,
    pca_threshold: float = 0.95,
    n_perms: int = 500,
    seed: int = 0,
) -> Dict:
    """Fit PCA basis + Procrustes rotation on TRAIN only, apply unchanged to TEST.

    Tests whether TEST's real agent pairing is better aligned under TRAIN's externally-fixed
    transform than a random re-pairing of TEST's own rows -- i.e. whether the alignment
    (not just its summary PR) generalizes to a mechanism it was never fit on.
    """
    fit = fit_mechanism_frame(xA_train, xB_train, pca_threshold)
    xA_test_p = _pca_transform(xA_test, fit["meanA"], fit["VtA"])
    xB_test_p = _pca_transform(xB_test, fit["meanB"], fit["VtB"])

    delta_test = (fit["R"] @ xA_test_p.T).T - xB_test_p
    n_test = delta_test.shape[0]
    Sigma_test = delta_test.T @ delta_test / n_test
    PR_transfer = participation_ratio(Sigma_test)

    # fraction of TEST's transferred residual variance inside TRAIN's F_hat
    proj = delta_test @ fit["F_hat"]  # [n_test, r_F]
    frac_in_F = float((proj**2).sum() / (delta_test**2).sum())
    isotropic_ref = fit["r_F"] / fit["k"]

    # held-out null: shuffle TEST's own row pairing, apply the SAME fixed transform
    rng = np.random.default_rng(seed)
    n = xA_test_p.shape[0]
    null_prs = []
    for _ in range(n_perms):
        perm = rng.permutation(n)
        d = (fit["R"] @ xA_test_p[perm].T).T - xB_test_p
        Sigma = d.T @ d / n
        null_prs.append(participation_ratio(Sigma))
    null_mean, null_std = float(np.mean(null_prs)), float(np.std(null_prs))

    return dict(
        k=fit["k"], r_F=fit["r_F"],
        PR_transfer=PR_transfer, null_mean=null_mean, null_std=null_std,
        transfer_significant=bool(PR_transfer < null_mean - 2 * null_std),
        frac_in_F=frac_in_F, isotropic_reference=isotropic_ref,
        n_test=n_test,
    )


def run(
    xA: np.ndarray, xB: np.ndarray,
    scenario_ids: List[str], mechanism: List[str],
    pca_threshold: float = 0.95,
) -> Dict:
    """End-to-end: center by scenario, split by mechanism, run all three analyses both
    directions (fit on privileged_ground / test on director_error, and vice versa)."""
    xA_c = center_by_scenario(xA, scenario_ids)
    xB_c = center_by_scenario(xB, scenario_ids)
    mech = np.asarray(mechanism)

    m_pg = mech == "privileged_ground"
    m_err = mech == "director_error"

    fit_pg = fit_mechanism_frame(xA_c[m_pg], xB_c[m_pg], pca_threshold)
    fit_err = fit_mechanism_frame(xA_c[m_err], xB_c[m_err], pca_threshold)

    angles = principal_angles_between_frames(fit_pg, fit_err)
    d = xA_c.shape[1]
    ref = random_subspace_angle_reference(d, fit_pg["r_F"], fit_err["r_F"])

    transfer_pg_to_err = held_out_transfer(
        xA_c[m_pg], xB_c[m_pg], xA_c[m_err], xB_c[m_err], pca_threshold
    )
    transfer_err_to_pg = held_out_transfer(
        xA_c[m_err], xB_c[m_err], xA_c[m_pg], xB_c[m_pg], pca_threshold
    )

    return dict(
        fit_privileged_ground=dict(k=fit_pg["k"], r_F=fit_pg["r_F"], PR=fit_pg["PR"],
                                    eigvals=fit_pg["eigvals"].tolist(), n=fit_pg["n"]),
        fit_director_error=dict(k=fit_err["k"], r_F=fit_err["r_F"], PR=fit_err["PR"],
                                 eigvals=fit_err["eigvals"].tolist(), n=fit_err["n"]),
        principal_angles=angles,
        random_subspace_angle_reference=ref,
        transfer_pg_to_err=transfer_pg_to_err,
        transfer_err_to_pg=transfer_err_to_pg,
    )
