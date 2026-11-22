"""
EM bootstrap for F/I/O subspace identification from paired LLM activations.

Implements Theorems 1 and 2 from appendix_A_formalization.md.
Exogenous event labels (from How_Many_Minds ground truth) keep the EM loop
out of the all-shared fixed point (Theorem 2c).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .grounding_estimator import pca_filter, participation_ratio, canonical_correlations


# ---------------------------------------------------------------------------
# Exogenous event detection
# ---------------------------------------------------------------------------

def detect_event_exogenous(
    llm_A_correct_on_B: bool,
    llm_B_correct_on_A: bool,
    prev_event: str = "null",
) -> str:
    """Classify a turn's grounding event from ground-truth comparison outcomes.

    Labels are exogenous (from dataset ground truth, not from the current subspace
    estimate) which is the condition that excludes the all-shared fixed point (Thm 2c).

    Args:
        llm_A_correct_on_B: LLM A's prediction of B's knowledge matches gt_B_knows.
        llm_B_correct_on_A: LLM B's prediction of A's knowledge matches gt_A_knows.
        prev_event: event type at the previous turn (for resolve detection).

    Returns:
        'agree' | 'disagree' | 'resolve' | 'null'
    """
    if llm_A_correct_on_B and llm_B_correct_on_A:
        if prev_event == "disagree":
            return "resolve"
        return "agree"
    else:
        return "disagree"


# ---------------------------------------------------------------------------
# Initialization (Theorem 1 seed)
# ---------------------------------------------------------------------------

def initialize_F_from_agreement(
    xA: np.ndarray,
    xB: np.ndarray,
    event_labels: List[str],
    r_F: Optional[int] = None,
    pca_threshold: float = 0.95,
) -> np.ndarray:
    """Initialize frame estimate F_hat from agree-step alignment residuals.

    Frame directions = those with small residual under agreement events.
    Uses PCA on agree-conditioned residuals; directions with near-zero
    eigenvalues identify F (Theorem 1 proof sketch).

    Returns F_hat [k, r_F] column-orthonormal (in PCA-projected space).
    """
    labels = np.array(event_labels)
    xA_p, k = pca_filter(xA, pca_threshold)
    xB_p, _ = pca_filter(xB, pca_threshold)
    k_min = min(xA_p.shape[1], xB_p.shape[1])
    xA_p, xB_p = xA_p[:, :k_min], xB_p[:, :k_min]

    agree_mask = labels == "agree"
    if agree_mask.sum() < 2:
        # Fallback: use all data if no agree events yet
        agree_mask = np.ones(len(labels), dtype=bool)

    from gen import procrustes  # noqa: PLC0415
    import sys
    from pathlib import Path
    _AA = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_AA))
    from gen import procrustes as _procrustes
    R, delta_agree = _procrustes(xA_p[agree_mask], xB_p[agree_mask])

    # Frame directions have small residual variance under agreement
    Sigma_agree = delta_agree.T @ delta_agree / agree_mask.sum()
    eigvals, eigvecs = np.linalg.eigh(Sigma_agree)
    # Sort ascending: smallest eigenvalues = most aligned = frame
    order = np.argsort(eigvals)
    eigvecs = eigvecs[:, order]

    if r_F is None:
        # Auto-detect: eigenvalues below 10% of max = frame directions
        threshold = 0.1 * eigvals.max()
        r_F = max(1, int((eigvals < threshold).sum()))

    return eigvecs[:, :r_F]  # [k_min, r_F]


# ---------------------------------------------------------------------------
# One EM refinement step (Theorem 1/2)
# ---------------------------------------------------------------------------

def refine_subspaces(
    xA: np.ndarray,
    xB: np.ndarray,
    delta: np.ndarray,
    event_labels: List[str],
    F_hat: np.ndarray,
    r_I: Optional[int] = None,
    r_O: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One EM step: given current F_hat and event labels, refine all subspaces.

    Theorem 1: F = directions with M_disagree ≈ 0 (small residual under disagreement).
    Theorem 2a: within I⊕O, O is identified by resolution-event motion toward I_B.

    Returns (F_hat_new [d, r_F], I_hat_A [d, r_I], O_hat_A [d, r_O]) in original space.
    """
    labels = np.array(event_labels)
    disagree_mask = labels == "disagree"
    resolve_mask = labels == "resolve"

    # --- Theorem 1: refine F from disagree-conditioned M_disagree ---
    if disagree_mask.sum() >= 2:
        delta_dis = delta[disagree_mask]
        M_dis = delta_dis.T @ delta_dis / disagree_mask.sum()
        eigvals_dis, eigvecs_dis = np.linalg.eigh(M_dis)
        order_dis = np.argsort(eigvals_dis)
        eigvecs_dis = eigvecs_dis[:, order_dis]
        r_F = F_hat.shape[1]
        F_hat_new = eigvecs_dis[:, :r_F]
    else:
        F_hat_new = F_hat

    # --- Theorem 2a: split I from O using resolution events ---
    d = delta.shape[1]
    # Divergent subspace = orthogonal complement of F_hat_new
    # Project delta onto divergent subspace
    P_F = F_hat_new @ F_hat_new.T
    delta_div = delta - delta @ P_F  # project out frame directions

    if resolve_mask.sum() >= 2:
        delta_div_res = delta_div[resolve_mask]
        # Resolution: A's O-directions move toward B's I
        # The direction of motion in A's divergent space = O_A direction
        # (toward B's actual I_B, which is the "resolved" state)
        _, s_res, Vt_res = np.linalg.svd(delta_div_res, full_matrices=False)
        r_O_eff = r_O if r_O is not None else max(1, len(s_res) // 2)
        O_hat_A = Vt_res[:r_O_eff].T  # [d, r_O] leading resolution directions
        # I_hat_A = remaining divergent directions orthogonal to O
        r_I_eff = r_I if r_I is not None else max(1, r_O_eff)
        I_hat_A = Vt_res[r_O_eff:r_O_eff + r_I_eff].T
    else:
        # Fallback: equal I/O split from SVD of all divergent mass
        _, _, Vt_div = np.linalg.svd(delta_div, full_matrices=False)
        r_each = max(1, d // 4)
        O_hat_A = Vt_div[:r_each].T
        I_hat_A = Vt_div[r_each:2 * r_each].T

    return F_hat_new, I_hat_A, O_hat_A


# ---------------------------------------------------------------------------
# Full EM bootstrap driver
# ---------------------------------------------------------------------------

def em_bootstrap(
    xA: np.ndarray,
    xB: np.ndarray,
    exogenous_labels: List[str],
    n_iter: int = 10,
    tau: float = 0.01,
    r_F: Optional[int] = None,
    pca_threshold: float = 0.95,
    convergence_tol: float = 1e-3,
) -> Dict:
    """Iterative EM identification of F, I_A, O_A from paired activations.

    Iterates: partial subspace estimate → (exogenous) event labels → refined estimate.
    Exogenous labels keep the loop from converging to the all-shared fixed point.

    Returns dict with F_hat, I_hat, O_hat, n_iters_to_converge, angle_history, converged.
    """
    from pathlib import Path
    import sys
    _AA = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_AA))
    from gen import procrustes as _procrustes

    # PCA projection
    xA_p, k = pca_filter(xA, pca_threshold)
    xB_p, _ = pca_filter(xB, pca_threshold)
    k_min = min(xA_p.shape[1], xB_p.shape[1])
    xA_p, xB_p = xA_p[:, :k_min], xB_p[:, :k_min]

    R, delta = _procrustes(xA_p, xB_p)

    # Initialize
    F_hat = initialize_F_from_agreement(xA, xB, exogenous_labels, r_F, pca_threshold)
    # Trim to projected dimension
    F_hat = F_hat[:k_min, :]

    angle_history: List[float] = []
    converged = False
    n_iters_done = 0

    for i in range(n_iter):
        F_new, I_hat, O_hat = refine_subspaces(
            xA_p, xB_p, delta, exogenous_labels, F_hat
        )
        # Measure canonical angle change between F_hat and F_new
        r = min(F_hat.shape[1], F_new.shape[1])
        s = np.linalg.svd(F_hat[:, :r].T @ F_new[:, :r], compute_uv=False)
        angle_change = float(np.arccos(np.clip(s.min(), -1, 1)))
        angle_history.append(angle_change)
        F_hat = F_new
        n_iters_done = i + 1
        if angle_change < convergence_tol:
            converged = True
            break

    return dict(
        F_hat=F_hat,
        I_hat=I_hat,
        O_hat=O_hat,
        n_iters_to_converge=n_iters_done,
        angle_history=angle_history,
        converged=converged,
        k=k_min,
    )


# ---------------------------------------------------------------------------
# Identifiability condition check (Appendix A.8)
# ---------------------------------------------------------------------------

def check_identifiability_conditions(
    event_labels: List[str],
    xA: np.ndarray,
    xB: np.ndarray,
    eta: float = 0.1,
    alpha: float = 0.05,
) -> Dict:
    """Check C1/C2/C3 conditions and rough sample-complexity bounds from Appendix A.8.

    Returns pass/fail per condition, event counts, and estimated minimum n needed.
    """
    labels = np.array(event_labels)
    n_agree = int((labels == "agree").sum())
    n_disagree = int((labels == "disagree").sum())
    n_resolve = int((labels == "resolve").sum())
    n_total = len(labels)

    # Rough r_eff estimate from PCA rank
    xA_p, k = pca_filter(xA, 0.95)
    r_eff = k

    # Sample bound formula from A.8 (simplified, log confidence term)
    import math
    log_conf = math.log(1 / alpha)
    n_needed_C1 = int(np.ceil((r_eff + log_conf) / eta**2))
    n_needed_C2 = int(np.ceil((r_eff + log_conf) / eta**2))
    n_needed_C3 = int(np.ceil((r_eff // 2 + log_conf) / eta**2))

    return dict(
        n_agree=n_agree,
        n_disagree=n_disagree,
        n_resolve=n_resolve,
        n_total=n_total,
        r_eff=r_eff,
        C1_pass=n_agree >= n_needed_C1,
        C2_pass=n_disagree >= n_needed_C2,
        C3_pass=n_resolve >= n_needed_C3,
        n_needed_C1=n_needed_C1,
        n_needed_C2=n_needed_C2,
        n_needed_C3=n_needed_C3,
    )
