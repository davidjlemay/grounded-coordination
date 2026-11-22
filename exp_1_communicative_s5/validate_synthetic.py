"""Validate the grounding estimator pipeline against synthetic data with a KNOWN F/I/O
decomposition and a KNOWN Cov_episode[delta_t] trajectory (synthetic_generator.py).

Runs the exact same estimator functions run_experiment.py/evaluate.py use on real LLM
activations -- utils.grounding_estimator, utils.subspace_id, utils.pr_trajectory -- on data
where the right answer is known by construction, and reports whether the pipeline recovers it.
This is the ground-truth check for the H2 sawtooth face-validity question: if the pipeline
recovers the correct contraction-at-resolve pattern here (where one is built into the
generative process), a failure to see it on real gemma-2-2b-it activations is evidence about
the model/testbed, not the estimator. If it does NOT recover it even here, the estimator itself
needs fixing before that conclusion is trustworthy.

Usage:
    python -m exp_1_communicative_s5.validate_synthetic
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from utils.grounding_estimator import (
    grounding_metrics_from_activations,
    center_by_scenario,
    pca_filter,
    participation_ratio,
)
from utils.subspace_id import em_bootstrap
from utils.pr_trajectory import compute_turn_pr_trajectory, verify_h2_turns, compute_turn_frame_coordination

from .synthetic_generator import SyntheticSpec, generate


def _principal_angle(A: np.ndarray, B: np.ndarray) -> float:
    """Largest principal angle (radians) between the subspaces spanned by A's and B's columns."""
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    r = min(Qa.shape[1], Qb.shape[1])
    s = np.linalg.svd(Qa[:, :r].T @ Qb[:, :r], compute_uv=False)
    return float(np.arccos(np.clip(s.min(), -1, 1)))


def main() -> None:
    spec = SyntheticSpec()
    print(f"Generating synthetic data: n_episodes={spec.n_episodes}, "
          f"true r_F={spec.r_F} r_I={spec.r_I} r_O={spec.r_O}, ambient d={spec.d}")
    ds = generate(spec)
    event_labels = [e["event_type"] for e in ds.events_log]

    print("\n=== H1: pooled vs. centered frame recovery (true r_F = "
          f"{spec.r_F}) ===")
    for label, (xA, xB) in [
        ("pooled", (ds.xA, ds.xB)),
        ("centered", (center_by_scenario(ds.xA, ds.scenario_ids),
                       center_by_scenario(ds.xB, ds.scenario_ids))),
    ]:
        metrics = grounding_metrics_from_activations(xA, xB, event_labels, n_boot=50, null_perms=100)
        print(f"[{label}] k={metrics['k']}  frame_dim={metrics['frame_dim']} "
              f"(significant={metrics['frame_dim_significant']}, elbow={metrics['frame_dim_elbow']})  "
              f"PR={metrics['PR']:.3f} vs null {metrics['null_mean']:.3f}+-{metrics['null_std']:.3f}  "
              f"significant={metrics['pr_significant']}")

    print("\n=== EM bootstrap: recovered F_hat vs. true Q_F (centered data) ===")
    xA_c = center_by_scenario(ds.xA, ds.scenario_ids)
    xB_c = center_by_scenario(ds.xB, ds.scenario_ids)
    bootstrap = em_bootstrap(xA_c, xB_c, event_labels, r_F=spec.r_F)
    print(f"converged={bootstrap['converged']} in {bootstrap['n_iters_to_converge']} iters, k={bootstrap['k']}")

    # F_hat lives in the PCA-projected k-dim space. gen.procrustes computes resid = R@xA - xB,
    # i.e. the residual (and hence F_hat, derived from its eigenvectors) is expressed in xB_p's
    # own PCA basis, NOT xA_p's -- project the TRUE Q_F basis through xB's PCA rotation to
    # compare in the same coordinates.
    k = bootstrap["k"]  # em_bootstrap's k_min = min(pca_filter(xA_c).k, pca_filter(xB_c).k)
    Xc = xB_c - xB_c.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    W = Vt[:k].T  # [d, k] ambient -> xB's PCA-space projection
    Q_F_in_pca_space = W.T @ ds.Q[:, :spec.r_F]  # [k, r_F]
    angle = _principal_angle(bootstrap["F_hat"], Q_F_in_pca_space)
    print(f"Principal angle between recovered F_hat and true Q_F (projected into PCA space): "
          f"{np.degrees(angle):.1f} deg  (0 deg = perfect recovery)")

    print("\n=== H2 PR trajectory: empirical (fixed, mean-centered) vs. analytic prediction ===")
    pr_traj = compute_turn_pr_trajectory(xA_c, xB_c, ds.events_log)
    h2 = verify_h2_turns(pr_traj)
    print(f"h2_supported={h2['h2_supported']}  contraction_delta={h2['contraction_delta']:.4f} "
          f"(want <0)  agree_branch_delta={h2['agree_branch_delta']:.4f}  "
          f"disagree_branch_delta={h2['disagree_branch_delta']:.4f} (want >0)")

    for br in ("agree", "disagree"):
        emp = pr_traj[br]["PR"]
        pred = ds.analytic_PR[br]
        print(f"\n branch={br}")
        print(f"  {'turn':>5} {'empirical PR':>14} {'predicted PR':>14} {'n':>6}")
        for t in range(len(emp)):
            print(f"  {t:>5} {emp[t]:>14.4f} {pred[t]:>14.4f} {pr_traj[br]['n'][t]:>6}")

    print("\n=== Repeated-measures frame coordination (H1-RM): should stay near/below "
          "isotropic reference r_F/k ===")
    fc = compute_turn_frame_coordination(xA_c, xB_c, ds.events_log, bootstrap["F_hat"])
    print(f"isotropic reference r_F/k = {fc['isotropic_reference']:.3f}")
    for br in fc["branches"]:
        frac = fc[br]["mean_shift_in_F_fraction"]
        lo, hi = fc[br]["mean_shift_in_F_ci_lo"], fc[br]["mean_shift_in_F_ci_hi"]
        print(f"  [{br}] mean_shift_in_F = {frac:.3f}  (95% CI [{lo:.3f}, {hi:.3f}])")


if __name__ == "__main__":
    main()
