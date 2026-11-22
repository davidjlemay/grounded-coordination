"""
Compare agreement-conditioned F identification against the pooled-elbow and resolved-split
fits, controlling for cross-task heterogeneity.

Motivation (docs/mirror_task_factorial_redesign_summary.md SS16): the first pass at this
comparison called subspace_id.initialize_F_from_agreement on the FULL pooled activation set
(all mechanisms x goal verbs x confident stylings), which conditions the residual estimate
on agree-labeled *rows* but does nothing about which *tasks* those rows come from -- so it
reintroduces exactly the cross-task heterogeneity SS8 diagnosed as inflating pooled PCA
dimensionality and diluting PR. The result (agreement-conditioning doesn't cleanly match the
pooled elbow, resolved=True, or resolved=False) was therefore confounded: it could reflect a
genuine identification-strategy disagreement, or it could just be the same heterogeneity
problem reappearing inside the agree-conditioned residual. This script redoes the comparison
scoped to a single mechanism by default (or --mechanism all, to reproduce the original
unrestricted/confounded comparison for reference), so heterogeneity is controlled for on
every side of the comparison, not just some.

Reuses cross_mechanism_transfer.fit_mechanism_frame (own-PCA per fit, mapped back to the
original activation-space dimension for comparison -- avoids the dimension-forcing artifact
from comparing large subspaces in an overly small shared coordinate system, see SS13-14) and
subspace_id.initialize_F_from_agreement (the theoretically-grounded, Theorem-1-motivated
alternative to blanket demeaning by a design variable, see SS10).

Usage:
    python -m exp_1_communicative_s5.analyze_agreement_conditioned_frame \\
        --results_dir results/google_gemma-2-2b-it_10592088/ \\
        --mechanism privileged_ground

Expects a results directory produced by run_experiment.py against a
mirror_task_generator_v2-style dataset (needs dialogues.jsonl with the mechanism/resolved/
confident structure that module's turn text implies; xA_last.npy/xB_last.npy/events.jsonl
as saved by run_experiment.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from utils.grounding_estimator import center_by_scenario
from utils.cross_mechanism_transfer import (
    fit_mechanism_frame, _pca_transform, _map_to_original_space, random_subspace_angle_reference,
)
from utils.subspace_id import initialize_F_from_agreement


_GOAL_VERBS = [
    "retrieve", "move to the desk", "hand to the supervisor",
    "place in the bin", "label and set aside",
]


# mirror_task_generator_v2.generate_dataset ids scenarios "dfv2_NNNNNN"; the other generators
# added alongside this script (mirror_task_generator_asymmetric.py: "dfa_", egocentric_probe_
# generator.py: "ego_") use different turn wording that the string-matching below doesn't
# understand -- pointed at their output it would silently misclassify mechanism/goal_verb
# rather than error, corrupting every downstream frame comparison.
_MIRROR_V2_SCENARIO_PREFIX = "dfv2_"


def _load_scenario_metadata(results_dir: Path):
    """mechanism/resolved/confident/goal_verb per scenario_id, inferred from dialogues.jsonl
    the same way SS9-16's ad hoc analysis scripts did (mirror_task_generator_v2 doesn't store
    these as explicit fields, only as turn text and gt_B_knows).

    This string-matching is tied specifically to mirror_task_generator_v2's exact phrasing;
    fail loudly rather than silently misclassify if pointed at a differently-worded dataset.
    """
    mech_map, res_map, conf_map, goal_map = {}, {}, {}, {}
    with open(results_dir / "dialogues.jsonl") as f:
        for line in f:
            dd = json.loads(line)
            sid = dd["scenario_id"]
            if not sid.startswith(_MIRROR_V2_SCENARIO_PREFIX):
                raise ValueError(
                    f"scenario_id '{sid}' does not start with '{_MIRROR_V2_SCENARIO_PREFIX}' -- "
                    f"this script's mechanism/resolved/confident/goal_verb inference is tied to "
                    f"mirror_task_generator_v2's exact turn phrasing and does not understand "
                    f"other generators' output (e.g. mirror_task_generator_asymmetric.py's "
                    f"'dfa_' or egocentric_probe_generator.py's 'ego_' scenarios)."
                )
            t1 = dd["turns"][1]["message"]
            mech_map[sid] = "privileged_ground" if "shared workspace, and a" in t1 else "director_error"
            res_map[sid] = dd["gt_B_knows"]
            t3 = dd["turns"][3]["message"]
            conf_map[sid] = t3.startswith("Understood") or t3.startswith("Got it")
            fact = dd["fact"]
            goal_map[sid] = next((g for g in _GOAL_VERBS if g in fact), None)
    return mech_map, res_map, conf_map, goal_map


def principal_angles(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Principal angles (degrees) between two orthonormal-column bases living in the same
    coordinate space (both already mapped to the original activation-space dimension)."""
    s = np.clip(np.linalg.svd(A.T @ B, compute_uv=False), -1.0, 1.0)
    return np.round(np.degrees(np.arccos(s)), 1)


def subspace_significance(
    xA_scope: np.ndarray, xB_scope: np.ndarray, fit_pooled: dict,
    F_hat: np.ndarray, n_perms: int, seed: int,
) -> dict:
    """Is the given subspace's residual, evaluated on the scope's own pooled data (using the
    scope-pooled PCA basis + rotation), lower than a random re-pairing null of the same data
    projected onto the same subspace? Magnitude (mean squared projected residual), not PR --
    same reasoning as H2's magnitude-vs-PR argument (main.tex S3.3): a small, fixed-dimension
    subspace makes PR uninformative, but a permutation-null magnitude test is well-defined and
    doesn't require refitting PCA per null draw (only the cheap Procrustes step)."""
    xA_p = _pca_transform(xA_scope, fit_pooled["meanA"], fit_pooled["VtA"])
    xB_p = _pca_transform(xB_scope, fit_pooled["meanB"], fit_pooled["VtB"])
    delta = (fit_pooled["R"] @ xA_p.T).T - xB_p
    trace_obs = float(((delta @ F_hat) ** 2).sum(axis=1).mean())

    rng = np.random.default_rng(seed)
    n = xA_p.shape[0]
    null_traces = []
    for _ in range(n_perms):
        perm = rng.permutation(n)
        d_ = (fit_pooled["R"] @ xA_p[perm].T).T - xB_p
        null_traces.append(float(((d_ @ F_hat) ** 2).sum(axis=1).mean()))
    null_mean, null_std = float(np.mean(null_traces)), float(np.std(null_traces))
    return dict(
        trace_observed=trace_obs, null_mean=null_mean, null_std=null_std,
        significant=bool(trace_obs < null_mean - 2 * null_std),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", required=True, type=Path)
    ap.add_argument(
        "--mechanism", default="privileged_ground",
        choices=["privileged_ground", "director_error", "all"],
        help="Restrict to one mechanism to control for cross-task heterogeneity (recommended). "
             "'all' reproduces the original SS16 unrestricted/confounded comparison for reference.",
    )
    ap.add_argument("--n_perms", type=int, default=500, help="Permutations for the significance null.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = args.results_dir
    xA = np.load(d / "xA_last.npy")
    xB = np.load(d / "xB_last.npy")
    events = [json.loads(l) for l in open(d / "events.jsonl")]
    scenario_ids = np.array([e["scenario_id"] for e in events])
    event_type_all = [e["event_type"] for e in events]

    mech_map, res_map, _, _ = _load_scenario_metadata(d)
    mech_arr = np.array([mech_map[sid] for sid in scenario_ids])
    res_arr = np.array([res_map[sid] for sid in scenario_ids])

    xA_c = center_by_scenario(xA, scenario_ids)
    xB_c = center_by_scenario(xB, scenario_ids)
    d_model = xA_c.shape[1]

    scope_mask = np.ones(len(scenario_ids), dtype=bool) if args.mechanism == "all" else mech_arr == args.mechanism
    n_episodes = len(set(scenario_ids[scope_mask].tolist()))
    print(f"Scope: mechanism={args.mechanism}  n_rows={int(scope_mask.sum())}  n_episodes={n_episodes}")

    xA_s, xB_s = xA_c[scope_mask], xB_c[scope_mask]
    res_s = res_arr[scope_mask]
    event_type_s = [event_type_all[i] for i in range(len(event_type_all)) if scope_mask[i]]

    t0 = time.time()
    fit_pooled = fit_mechanism_frame(xA_s, xB_s)
    fit_T = fit_mechanism_frame(xA_s[res_s], xB_s[res_s])
    fit_F = fit_mechanism_frame(xA_s[~res_s], xB_s[~res_s])
    print(
        f"fits done: pooled k={fit_pooled['k']} r_F={fit_pooled['r_F']} PR={fit_pooled['PR']:.4f} | "
        f"resolved=True k={fit_T['k']} r_F={fit_T['r_F']} PR={fit_T['PR']:.4f} | "
        f"resolved=False k={fit_F['k']} r_F={fit_F['r_F']} PR={fit_F['PR']:.4f}  ({time.time()-t0:.0f}s)"
    )

    F_full_pooled = _map_to_original_space(fit_pooled["F_hat"], fit_pooled["VtB"])
    F_full_T = _map_to_original_space(fit_T["F_hat"], fit_T["VtB"])
    F_full_F = _map_to_original_space(fit_F["F_hat"], fit_F["VtB"])

    for r_F, label in [(None, "auto"), (fit_pooled["r_F"], f"forced={fit_pooled['r_F']}")]:
        F_hat_agree = initialize_F_from_agreement(xA_s, xB_s, event_type_s, r_F=r_F)
        r_actual = F_hat_agree.shape[1]
        print(f"\nagreement-conditioned r_F ({label}) = {r_actual}  ({time.time()-t0:.0f}s)")

        F_full_agree = fit_pooled["VtB"].T @ F_hat_agree

        print(f"  vs pooled elbow (r={fit_pooled['r_F']}):  {principal_angles(F_full_agree, F_full_pooled)}")
        print(f"  vs resolved=True (r={fit_T['r_F']}):      {principal_angles(F_full_agree, F_full_T)}")
        print(f"  vs resolved=False (r={fit_F['r_F']}):     {principal_angles(F_full_agree, F_full_F)}")

        ref = random_subspace_angle_reference(d_model, r_actual, fit_F["r_F"], n_reps=100, seed=args.seed)
        print(f"  chance ref (r={r_actual} vs r={fit_F['r_F']}, d={d_model}): {ref['mean']:.1f}+-{ref['std']:.1f}")

        sig = subspace_significance(xA_s, xB_s, fit_pooled, F_hat_agree, args.n_perms, args.seed)
        print(
            f"  significance vs scope-pooled data: trace={sig['trace_observed']:.4f} "
            f"null={sig['null_mean']:.4f}+-{sig['null_std']:.4f} significant={sig['significant']}"
        )

    print(f"\n(total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
