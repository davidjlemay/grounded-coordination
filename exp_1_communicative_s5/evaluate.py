"""
Offline analysis: H1/H2 verification, per-layer PR heatmap, persistent homology, plots.

Run after run_experiment.py has saved activations to disk.

Usage:
    python evaluate.py --results_dir outputs/gemma-2b/ [--compare_dirs outputs/gemma-9b/ ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from utils.event_logger import load_events
from utils.grounding_estimator import (
    grounding_metrics_from_activations,
    grounding_metrics_all_layers,
    compute_alignment_residual,
    center_by_scenario,
)
from utils.subspace_id import em_bootstrap, check_identifiability_conditions
from utils.hmm_mechanics import predict_frame_geometry, compare_to_observed
from utils.tda_probing import event_filtered_persistence, compare_persistence_diagrams, detect_sawtooth
from utils.pr_trajectory import (
    compute_turn_pr_trajectory,
    verify_h2_turns,
    verify_h2_magnitude,
    plot_pr_trajectory,
    compute_turn_frame_coordination,
    plot_frame_coordination,
    branch_labels_from_events,
)
from utils.invariant_core import (
    fit_pooled_basis,
    fit_condition_in_shared_basis,
    invariant_core_basis_nway,
    test_core_significance,
)


# ---------------------------------------------------------------------------
# Verification decisions
# ---------------------------------------------------------------------------

def verify_h1_controlled(metrics: Dict, bootstrap: Dict) -> Dict:
    """H1 supported if:
    - PR is significantly below random-rotation null
    - At least 1 leading canonical correlation clears its permutation-null threshold
      (frame_dim >= 1; see utils.grounding_estimator.canonical_corr_null / frame_dim_from_null
      -- an upper-tail-of-null cutoff per Appendix A.3/A.7, not a fixed constant like 0.9)
    - EM bootstrap converged
    """
    pr_ok = metrics.get("pr_significant", False)
    frame_dim = metrics.get("frame_dim", 0)
    frame_corr_ok = frame_dim >= 1
    bootstrap_ok = bootstrap.get("converged", False)

    return dict(
        pr_significant=pr_ok,
        frame_canonical_corr_ok=frame_corr_ok,
        frame_dim=frame_dim,
        bootstrap_converged=bootstrap_ok,
        h1_supported=pr_ok and frame_corr_ok,
    )


def verify_h2_sawtooth(pr_trajectory: List[float], event_labels: List[str]) -> Dict:
    """H2 supported if sawtooth_score > 0.5 (majority of disagree events are local PR maxima)."""
    result = detect_sawtooth(pr_trajectory, event_labels)
    return dict(
        **result,
        h2_supported=result["sawtooth_score"] > 0.5,
    )


def compute_invariant_core(
    xA: np.ndarray,
    xB: np.ndarray,
    events_log: List[Dict],
    pca_threshold: float = 0.95,
    angle_threshold_deg: float = 20.0,
    n_perms: int = 500,
    seed: int = 0,
    min_branch_n: int = 8,
) -> Optional[Dict]:
    """Cross-branch-invariant F (utils/invariant_core.py; see its module docstring). Splits
    rows by the same final-turn branch label pr_trajectory uses, fits F independently per
    branch in one shared pooled PCA/Procrustes basis, and keeps only the directions with small
    principal angle across ALL qualifying branches simultaneously
    (utils.invariant_core.invariant_core_basis_nway -- the N-way generalization of the
    pairwise method, correct for both the common 2-way agree/disagree split and a 3-way
    agree/disagree/resolve split alike; verified to recover the identical subspace as the
    original pairwise construction at N=2). Components that are low-residual only because
    agents track branch outcome consistently (grounding state, which belongs to I/O, not F)
    get dropped, refining the pooled elbow's r_F into a genuinely branch-independent core.

    Branches with fewer than min_branch_n rows are dropped rather than aborting the whole
    computation (e.g. a `resolve` branch with a handful of stragglers doesn't block computing
    the agree/disagree core). Returns None if fewer than 2 branches have enough rows.
    """
    branch = branch_labels_from_events(events_log)
    masks = {br: branch == br for br in sorted(set(branch.tolist()))}
    branches = [br for br, mask in masks.items() if mask.sum() >= min_branch_n]
    if len(branches) < 2:
        return None

    pooled = fit_pooled_basis(xA, xB, pca_threshold)
    fits = {br: fit_condition_in_shared_basis(pooled, masks[br]) for br in branches}
    core = invariant_core_basis_nway(
        [fits[br] for br in branches], angle_threshold_deg=angle_threshold_deg,
    )
    significance = test_core_significance(pooled, core["core_basis"], n_perms=n_perms, seed=seed)

    return dict(
        branches=branches,
        r_F={br: fits[br]["r_F"] for br in branches},
        r_core=core["r_core"],
        # angles of the final kept directions against the last-chained condition specifically
        # (see invariant_core_basis_nway's docstring on why chaining, not an angle averaged/
        # aggregated across all conditions at once).
        final_step_angles_deg=core["final_step_angles_deg"],
        significance=significance,
    )


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------

def run_full_analysis(
    results_dir: str,
    n_iter_bootstrap: int = 10,
    max_ph_points: int = 500,
    center_by_scenario_flag: bool = False,
    out_suffix: str = "",
) -> Dict:
    """Load saved activations and run the full H1/H2 analysis suite.

    center_by_scenario_flag: if True, apply utils.grounding_estimator.center_by_scenario to
    xA/xB before any analysis -- removes each episode's own mean so pooled PCA/Procrustes see
    within-episode (turn) variation instead of being dominated by cross-scenario content
    variance. Requires events.jsonl (for scenario ids). Run alongside the uncentered analysis
    (out_suffix distinguishes the saved files) rather than in place of it -- centering also
    removes any constant-across-turns frame signal, so the two configs answer different
    questions and should be compared, not substituted.
    """
    rdir = Path(results_dir)

    xA = np.load(rdir / "xA_last.npy")
    xB = np.load(rdir / "xB_last.npy")
    event_labels = np.load(rdir / "events.npy", allow_pickle=True).tolist()

    with open(rdir / "results.json") as f:
        saved_results = json.load(f)

    print(f"Loaded {len(xA)} samples, d={xA.shape[1]}")
    print(f"Event profile: {saved_results.get('event_profile', {})}")

    # Load the per-row event log early (scenario_id needed for episode-level bootstrap CIs,
    # the turn-wise H2/subspace-validity analysis below, and centering).
    event_log_path = rdir / "events.jsonl"
    events_log: Optional[List[Dict]] = load_events(str(event_log_path)) if event_log_path.exists() else None
    scenario_ids = [e["scenario_id"] for e in events_log] if events_log else None

    if center_by_scenario_flag:
        if scenario_ids is None:
            raise ValueError("center_by_scenario_flag requires events.jsonl (for scenario ids)")
        xA = center_by_scenario(xA, scenario_ids)
        xB = center_by_scenario(xB, scenario_ids)
        print("Applied per-scenario centering (within-episode transform) before analysis.")

    # --- Identifiability ---
    id_check = check_identifiability_conditions(event_labels, xA, xB)
    print(f"Identifiability: C1={id_check['C1_pass']} C2={id_check['C2_pass']} C3={id_check['C3_pass']}")

    # --- Grounding metrics on last layer ---
    metrics = grounding_metrics_from_activations(xA, xB, event_labels, scenario_ids=scenario_ids)

    # --- EM bootstrap ---
    # r_F pinned to the same frame_dim reported in metrics (elbow ∩ null-significant), rather
    # than em_bootstrap's own independent "eigenvalues < 10% of max" auto-detection default --
    # otherwise F_hat's dimensionality could silently disagree with the frame_dim shown in plots.
    bootstrap = em_bootstrap(xA, xB, event_labels, n_iter=n_iter_bootstrap, r_F=metrics["frame_dim"])
    print(f"EM bootstrap: converged={bootstrap['converged']} in {bootstrap['n_iters_to_converge']} iters")

    # --- H1 verification ---
    h1_result = verify_h1_controlled(metrics, bootstrap)
    print(f"H1: {h1_result}")

    # --- H2 sawtooth: real per-turn PR trajectory, split by each scenario's final-turn outcome ---
    pr_traj: Optional[Dict] = None
    frame_coordination: Optional[Dict] = None
    if events_log is not None:
        pr_traj = compute_turn_pr_trajectory(xA, xB, events_log)
        # Primary H2 readout: raw magnitude (trace), not PR -- PR is provably blind to uniform
        # contraction across the divergent block (see utils.pr_trajectory.verify_h2_turns'
        # docstring caveat and exp_1_communicative_s5/validate_synthetic.py). verify_h2_turns
        # (PR-based) is kept as a secondary shape/concentration diagnostic, not the headline test.
        #
        # Both raise ValueError if the data doesn't follow the scripted disagree->disagree->
        # resolve->{agree|disagree} turn schedule they assume (see pr_trajectory._validate_
        # resolve_schedule) -- a real, data-dependent condition, not a code bug: which turn a
        # scenario's predictions actually become correct is a per-scenario, model-dependent
        # readout (utils.subspace_id.detect_event_exogenous), not fixed by the scenario's
        # scripted design. This is expected to be more common on real LLM activations than on
        # scripted/synthetic data, and must not be allowed to abort H1/PH/frame_coordination/
        # invariant_core along with it -- those don't share this assumption.
        try:
            h2_magnitude_result = verify_h2_magnitude(pr_traj)
            h2_result = verify_h2_turns(pr_traj)
            print(f"H2 (magnitude, primary): {h2_magnitude_result}")
        except ValueError as e:
            print(f"WARNING: H2 turn-schedule assumption violated, skipping H2: {e}")
            h2_magnitude_result = dict(h2_supported=False, reason=f"turn-schedule assumption violated: {e}")
            h2_result = dict(h2_supported=False, reason=f"turn-schedule assumption violated: {e}")
        # Frame coordination, scoped to F (not the whole retained subspace) and treating turn as
        # a repeated-measures factor. Run on BOTH configs (not just centered) -- this is the
        # successor to the old unconditional turn_subspace_validity check, and gating it behind
        # center_by_scenario_flag would silently drop that anomaly-flagging coverage on the
        # default (uncentered) analysis.json/plots, which are still generated first. The
        # readout is admittedly less informative uncentered (uncentered frame_dim isn't
        # PR-significant; see H1 comparison), but it still flags gross frame drift, which is
        # the point of the check.
        frame_coordination = compute_turn_frame_coordination(xA, xB, events_log, bootstrap["F_hat"])
        iso = frame_coordination["isotropic_reference"]
        for br in frame_coordination["branches"]:
            frac = frame_coordination[br]["mean_shift_in_F_fraction"]
            lo = frame_coordination[br]["mean_shift_in_F_ci_lo"]
            hi = frame_coordination[br]["mean_shift_in_F_ci_hi"]
            print(f"Frame coordination ('{br}'): between-turn mean shift in F = {frac:.3f} "
                  f"(95% CI [{lo:.3f}, {hi:.3f}]; isotropic reference = {iso:.3f})")
            if not np.isnan(frac) and frac <= iso:
                print(f"WARNING: frame coordination ('{br}') between-turn mean shift in F "
                      f"({frac:.3f}) is at or below the isotropic reference ({iso:.3f}) -- "
                      f"turn-to-turn drift is not concentrated in F; treat F as locally "
                      f"unrepresentative for this branch.")
    else:
        h2_result = dict(h2_supported=False, reason="no events.jsonl found")
        h2_magnitude_result = dict(h2_supported=False, reason="no events.jsonl found")
    print(f"H2 (PR, secondary/shape diagnostic): {h2_result}")

    # --- Invariant core: cross-branch-invariant F, refining the pooled elbow's r_F ---
    invariant_core_result: Optional[Dict] = None
    if events_log is not None:
        invariant_core_result = compute_invariant_core(xA, xB, events_log)
        if invariant_core_result is not None:
            ic = invariant_core_result
            print(f"Invariant core: branches={ic['branches']}, r_F={ic['r_F']}, "
                  f"r_core={ic['r_core']}, "
                  f"final-step angles (deg)={ic['final_step_angles_deg']}, "
                  f"significant={ic['significance']['significant']}")
        else:
            print("Invariant core: skipped (need >= 2 branches with enough rows each)")

    # --- Persistent homology cross-check (subsample for speed) ---
    ph_results: Dict = {}
    if max_ph_points > 0:
        try:
            from utils.grounding_estimator import pca_filter
            xA_p = pca_filter(xA, 0.95)[0]
            xB_p = pca_filter(xB, 0.95)[0]
            k = min(xA_p.shape[1], xB_p.shape[1])
            xA_p, xB_p = xA_p[:, :k], xB_p[:, :k]

            idx = np.random.default_rng(0).choice(len(xA_p), min(max_ph_points, len(xA_p)), replace=False)
            labels_sub = [event_labels[i] for i in idx]

            st_agree = event_filtered_persistence(xA_p[idx], labels_sub, "agree", max_dim=1)
            st_disagree = event_filtered_persistence(xA_p[idx], labels_sub, "disagree", max_dim=1)

            if st_agree is not None and st_disagree is not None:
                ph_dist = compare_persistence_diagrams(st_agree, st_disagree, max_dim=1)
                ph_results = dict(
                    agree_vs_disagree_bottleneck=ph_dist,
                    ph_computed=True,
                )
            else:
                ph_results = dict(ph_computed=False, reason="too_few_samples_per_event")
        except ImportError:
            ph_results = dict(ph_computed=False, reason="gudhi_not_available")

    analysis = dict(
        identifiability=id_check,
        metrics=metrics,
        bootstrap=dict(
            converged=bootstrap["converged"],
            n_iters=bootstrap["n_iters_to_converge"],
            angle_history=bootstrap["angle_history"],
        ),
        h1=h1_result,
        h2=h2_magnitude_result,       # primary H2 readout (magnitude/trace)
        h2_pr=h2_result,              # secondary shape/concentration diagnostic (PR)
        ph=ph_results,
        pr_trajectory=pr_traj,
        frame_coordination=frame_coordination,
        invariant_core=invariant_core_result,
    )

    out_path = rdir / f"analysis{out_suffix}.json"
    with open(out_path, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"Analysis saved to {out_path}")

    return analysis


def plot_results(results_dir: str, out_suffix: str = "") -> None:
    """Generate diagnostic plots from saved analysis."""
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rdir = Path(results_dir)
    with open(rdir / f"analysis{out_suffix}.json") as f:
        analysis = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # --- Canonical angle spectrum ---
    ax = axes[0]
    corrs = analysis["metrics"].get("canonical_corrs", [])
    null_threshold = analysis["metrics"].get("canonical_corr_null_threshold", [])
    frame_dim = analysis["metrics"].get("frame_dim")
    frame_dim_sig = analysis["metrics"].get("frame_dim_significant")
    frame_dim_elbow = analysis["metrics"].get("frame_dim_elbow")
    frame_dim_elbow_corr = analysis["metrics"].get("frame_dim_elbow_corr")
    ci_lo = analysis["metrics"].get("canonical_corrs_ci_lo", [])
    ci_hi = analysis["metrics"].get("canonical_corrs_ci_hi", [])
    if corrs:
        idx = list(range(len(corrs)))
        bar_colors = ["seagreen" if i < (frame_dim or 0) else "steelblue" for i in idx]
        ax.bar(idx, corrs, color=bar_colors, alpha=0.8)
        if ci_lo and ci_hi:
            corrs_arr = np.array(corrs)
            # Clip to >= 0: episode-resampled bootstrap CIs can bracket outside the full-sample
            # point estimate (different resampling unit than the point estimate itself), which
            # matplotlib's errorbar rejects as a negative yerr.
            yerr = np.vstack([corrs_arr - np.array(ci_lo), np.array(ci_hi) - corrs_arr]).clip(min=0)
            ax.errorbar(idx, corrs, yerr=yerr, fmt="none", color="black", capsize=3,
                        label="bootstrap 95% CI (episode-resampled)")
        if null_threshold:
            ax.step(idx, null_threshold, where="mid", color="gold", linestyle="--",
                    label="permutation-null threshold (95th pct)")
        if frame_dim_elbow is not None and frame_dim_elbow < len(corrs):
            # Elbow is computed on raw residual eigenvalues (magnitude), not on the correlations
            # plotted here -- positioned on this axis for reference, but it's a different basis
            # than the correlation-based elbow (frame_dim_elbow_corr, shown for comparison).
            ax.axvline(frame_dim_elbow - 0.5, color="gray", linestyle=":",
                       label=f"elbow on residual magnitude, r_F={frame_dim_elbow}"
                             f"  (corr-based elbow: {frame_dim_elbow_corr})")
        ax.set_xlabel("Component index")
        ax.set_ylabel("Canonical correlation")
        ax.set_title(f"Canonical correlation spectrum (last layer)  r_F={frame_dim}")
        ax.legend()

    # --- PR vs. null distribution ---
    ax = axes[1]
    pr = analysis["metrics"].get("PR", 0)
    pr_ci_lo = analysis["metrics"].get("PR_ci_lo", pr)
    pr_ci_hi = analysis["metrics"].get("PR_ci_hi", pr)
    null_mean = analysis["metrics"].get("null_mean", 0)
    null_std = analysis["metrics"].get("null_std", 0)
    ax.bar(["Observed PR", "Null mean"], [pr, null_mean],
           color=["coral", "gray"], alpha=0.7)
    ax.errorbar(["Observed PR"], [pr], yerr=[[max(0.0, pr - pr_ci_lo)], [max(0.0, pr_ci_hi - pr)]],
                fmt="none", color="black", capsize=5, label="bootstrap 95% CI (episode-resampled)")
    ax.errorbar(["Null mean"], [null_mean], yerr=[2 * null_std],
                fmt="none", color="black", capsize=5)
    ax.set_ylabel("Participation ratio")
    ax.set_title(f"PR vs. null  (significant={analysis['h1'].get('pr_significant')})")
    ax.legend(fontsize=8)

    plt.tight_layout()
    out = rdir / f"analysis_plots{out_suffix}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plots saved to {out}")

    if analysis.get("pr_trajectory"):
        plot_pr_trajectory(analysis["pr_trajectory"], str(rdir / f"pr_trajectory{out_suffix}.png"))

    if analysis.get("frame_coordination"):
        plot_frame_coordination(analysis["frame_coordination"], str(rdir / f"frame_coordination{out_suffix}.png"))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Grounded Other-Models: offline analysis")
    parser.add_argument("--results_dir", required=True, help="Directory with run_experiment.py outputs")
    parser.add_argument("--compare_dirs", nargs="*", default=[], help="Additional results dirs to compare")
    parser.add_argument("--plot", action="store_true", help="Generate diagnostic plots")
    parser.add_argument("--n_iter_bootstrap", type=int, default=10)
    parser.add_argument(
        "--center_by_scenario", action="store_true",
        help="Remove each episode's own mean before analysis (isolates within-episode/turn "
             "variation from cross-scenario content variance). Writes to *_centered.* files "
             "alongside the uncentered ones rather than overwriting them.",
    )
    args = parser.parse_args()
    out_suffix = "_centered" if args.center_by_scenario else ""

    analysis = run_full_analysis(
        args.results_dir, args.n_iter_bootstrap,
        center_by_scenario_flag=args.center_by_scenario, out_suffix=out_suffix,
    )

    if args.plot:
        plot_results(args.results_dir, out_suffix=out_suffix)

    if args.compare_dirs:
        print("\n--- Cross-model comparison ---")
        for d in args.compare_dirs:
            other = run_full_analysis(
                d, args.n_iter_bootstrap,
                center_by_scenario_flag=args.center_by_scenario, out_suffix=out_suffix,
            )
            print(f"{d}: PR={other['metrics']['PR']:.3f} "
                  f"H1={other['h1']['h1_supported']} H2={other['h2']['h2_supported']}")


if __name__ == "__main__":
    main()
