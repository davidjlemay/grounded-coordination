"""
ANOVA-style invariance test: each condition's own separately-fit frame vs. the pooled
(grand) fit, plus a basis-adequacy diagnostic -- does the pooled PCA actually explain each
condition's own variance well, or are results built on it (utils/invariant_core.py, docs
SS12-13) resting on a poor-fitting shared coordinate system?

Two things this module adds beyond cross_mechanism_transfer.py:

1. subspace_adequacy: for a condition's own (mean-centered) activations, what fraction of
   its own variance does an EXTERNALLY-SUPPLIED basis (e.g. the pooled fit's Vt) capture,
   vs. what that condition's own separately-fit PCA captures by construction (~95%, the
   fitting threshold). A large gap means the shared basis used in invariant_core.py is a
   poor fit for that condition specifically.

2. angle_from_pooled: proper one-vs-grand comparison (not pairwise-vs-every-other-condition)
   -- each condition gets its own separately-fit frame (cross_mechanism_transfer.fit_mechanism_frame,
   own PCA, mapped back to the original d_model space, so no dimension-forcing artifact from
   comparing large subspaces in a small ambient space -- see docs SS13's caveat), compared
   directly against a frame fit the same way on the FULL pooled set. This is the Grassmannian
   analogue of each group's deviation from the grand mean in a one-way ANOVA, which is the
   right generalization for >2 conditions (mechanism/resolved are 2-way, where this and a
   direct pairwise comparison carry similar information by the k=2 ANOVA identity; goal_verb
   is 5-way, where pairwise-averaging is not a proper between-group statistic and this is).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from gen import procrustes  # noqa: E402
from .cross_mechanism_transfer import (
    fit_mechanism_frame, principal_angles_between_frames, random_subspace_angle_reference,
    _pca_transform, _map_to_original_space,
)
from .grounding_estimator import _bootstrap_indices


def subspace_adequacy(X: np.ndarray, Vt_external: np.ndarray) -> Dict:
    """Fraction of X's OWN variance (centered by its own mean) captured by an externally
    supplied basis's row space, vs. what X's own PCA would capture at the standard 0.95
    threshold (by construction)."""
    Xc = X - X.mean(axis=0)
    total_var = float((Xc**2).sum())
    proj_var = float(((Xc @ Vt_external.T) ** 2).sum())
    frac_external = proj_var / total_var if total_var > 0 else float("nan")
    return dict(frac_var_explained_by_external_basis=frac_external, frac_var_own_basis=0.95)


def angle_from_pooled(fit_condition: Dict, fit_pooled: Dict) -> Dict:
    ang = principal_angles_between_frames(fit_condition, fit_pooled)
    return ang


def run_factor(
    xA: np.ndarray, xB: np.ndarray, levels: Dict[str, np.ndarray],
    fit_pooled: Dict, d_model: int, pca_threshold: float = 0.95,
) -> Dict:
    """For each level of a factor (level_name -> boolean row mask), fit its own frame,
    check basis adequacy against the pooled Vt, and compute its angle from the pooled frame.
    """
    out = {}
    for name, mask in levels.items():
        fit = fit_mechanism_frame(xA[mask], xB[mask], pca_threshold)
        adeqA = subspace_adequacy(xA[mask], fit_pooled["VtA"])
        adeqB = subspace_adequacy(xB[mask], fit_pooled["VtB"])
        ang = angle_from_pooled(fit, fit_pooled)
        ref = random_subspace_angle_reference(d_model, fit["r_F"], fit_pooled["r_F"], n_reps=100)
        out[name] = dict(
            n=int(mask.sum()), k=fit["k"], r_F=fit["r_F"], PR=fit["PR"],
            adequacy_A=adeqA["frac_var_explained_by_external_basis"],
            adequacy_B=adeqB["frac_var_explained_by_external_basis"],
            angle_from_pooled_deg=ang["angles_deg"], mean_angle_deg=ang["mean_angle_deg"],
            chance_ref=(ref["mean"], ref["std"]),
        )
    return out


def bootstrap_angle_from_pooled(
    xA_cond: np.ndarray, xB_cond: np.ndarray, scenario_ids_cond: List[str],
    fit_cond: Dict, fit_pooled: Dict, n_boot: int = 500, seed: int = 0,
) -> Dict:
    """Episode-level bootstrap CI on the condition-vs-pooled principal angles.

    Holds the condition's own PCA basis (fit_cond['VtA']/['VtB']) and the pooled reference
    frame (fit_pooled['F_hat']) FIXED at their values on the real data; only the Procrustes
    rotation and residual eigendecomposition are refit per resample. Matches
    grounding_estimator.bootstrap_pr's convention (fixed PCA projection, cheap per-replicate
    refit) and its choice of resampling unit (episode, not row, via _bootstrap_indices --
    rows from the same episode share that episode's frame latent and aren't independent).
    """
    xA_p = _pca_transform(xA_cond, fit_cond["meanA"], fit_cond["VtA"])
    xB_p = _pca_transform(xB_cond, fit_cond["meanB"], fit_cond["VtB"])
    r_F = fit_cond["r_F"]
    F_full_pooled = _map_to_original_space(fit_pooled["F_hat"], fit_pooled["VtB"])

    rng = np.random.default_rng(seed)
    n = xA_p.shape[0]
    angle_samples = []
    for _ in range(n_boot):
        idx = _bootstrap_indices(n, scenario_ids_cond, rng)
        _, delta_b = procrustes(xA_p[idx], xB_p[idx])
        Sigma_b = delta_b.T @ delta_b / len(idx)
        _, eigvecs_b = np.linalg.eigh(Sigma_b)  # ascending
        F_hat_b = eigvecs_b[:, :r_F]
        F_full_b = fit_cond["VtB"].T @ F_hat_b  # fixed basis -> original space
        s = np.clip(np.linalg.svd(F_full_b.T @ F_full_pooled, compute_uv=False), -1.0, 1.0)
        angle_samples.append(np.degrees(np.arccos(s)))
    angle_samples = np.array(angle_samples)  # [n_boot, r_F]
    return dict(
        angles_lo=np.percentile(angle_samples, 2.5, axis=0).tolist(),
        angles_hi=np.percentile(angle_samples, 97.5, axis=0).tolist(),
        angles_median=np.median(angle_samples, axis=0).tolist(),
        angles_std=angle_samples.std(axis=0).tolist(),
    )
