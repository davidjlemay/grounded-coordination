"""
Post-hoc correction for the gt_A/gt_B target-pairing bug fixed in run_experiment.py:139 and
probe_layer_position.py:280 (see notes/qwen2.5_32b_second_cluster_replication.md §4 and
notes/multimodel_branch_assessment_and_probe_fix.md).

Every dataset in this project (mirror_task_generator*, egocentric_probe_generator) asks BOTH
agents the identical fixed query naming the Follower (B), so role B's correctness -- and every
event_type/branch label derived from it -- was graded against the wrong ground truth
(gt_A_at_turn instead of gt_B_at_turn) in every run made before this fix.

No re-inference is needed: gt_A_at_turn, gt_B_at_turn, llm_A_predicts_B_knows and
llm_B_predicts_A_knows are already logged per (scenario, turn) in events.jsonl, so event_type
can be recomputed directly from those. probe_layer_position.py itself needs no data patch --
it reads gt_A_at_turn/gt_B_at_turn straight from events.jsonl, so simply re-running it (now
fixed) is sufficient for the probe. This script's job is narrower: patch events.jsonl/events.npy
so the evaluate.py-side metrics that key off the *derived* event_type (invariant_core,
frame_coordination, H2, check_identifiability_conditions) stop reading the old branch labels.

The event_type recomputation is a pure function of already-logged fields (not of the previous
event_type value), so re-running this script on an already-patched directory is a no-op --
safe to call more than once. A one-time backup of the original events.jsonl/events.npy is kept
as events.jsonl.pre_gt_b_fix / events.npy.pre_gt_b_fix for audit.

Usage:
    python -m exp_1_communicative_s5.recompute_corrected_events --results_dir results/<run>
    python -m exp_1_communicative_s5.recompute_corrected_events --results_root results/  # every subdir
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from utils.subspace_id import detect_event_exogenous


def _recompute_event_types(events: List[Dict]) -> List[str]:
    """Same sequencing run_experiment.py's own loop uses: prev_event resets to 'null' at the
    start of each dialogue (turn_idx == 0), and both roles are graded against gt_B_at_turn."""
    new_types = []
    prev_event = "null"
    for row in events:
        if row["turn_idx"] == 0:
            prev_event = "null"
        gt_B = str(bool(row["gt_B_at_turn"]))
        correct_A = (row["llm_A_predicts_B_knows"] == gt_B)
        correct_B = (row["llm_B_predicts_A_knows"] == gt_B)  # was gt_A_at_turn -- the bug
        event = detect_event_exogenous(correct_A, correct_B, prev_event)
        new_types.append(event)
        prev_event = event
    return new_types


def recompute_results_dir(results_dir: Path) -> Dict:
    events_path = results_dir / "events.jsonl"
    npy_path = results_dir / "events.npy"
    if not events_path.exists():
        return {"results_dir": str(results_dir), "skipped": "no events.jsonl"}

    with open(events_path) as f:
        events = [json.loads(line) for line in f if line.strip()]
    if not events or "gt_B_at_turn" not in events[0]:
        return {"results_dir": str(results_dir), "skipped": "no gt_B_at_turn field"}

    old_types = [row["event_type"] for row in events]
    new_types = _recompute_event_types(events)

    backup_jsonl = results_dir / "events.jsonl.pre_gt_b_fix"
    if not backup_jsonl.exists():
        backup_jsonl.write_text(events_path.read_text())
    backup_npy = results_dir / "events.npy.pre_gt_b_fix"
    if npy_path.exists() and not backup_npy.exists():
        np.save(backup_npy, np.load(npy_path, allow_pickle=True))

    for row, event in zip(events, new_types):
        row["event_type"] = event
    with open(events_path, "w") as f:
        for row in events:
            f.write(json.dumps(row) + "\n")
    if npy_path.exists():
        np.save(npy_path, np.array(new_types))

    def _profile(types):
        vals, counts = np.unique(types, return_counts=True)
        return dict(zip(vals.tolist(), counts.tolist()))

    n_changed = sum(1 for a, b in zip(old_types, new_types) if a != b)
    return {
        "results_dir": str(results_dir),
        "n_rows": len(events),
        "n_changed": n_changed,
        "profile_before": _profile(old_types),
        "profile_after": _profile(new_types),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--results_dir", type=Path, help="Single results directory to patch")
    group.add_argument("--results_root", type=Path, help="Patch every immediate subdirectory containing events.jsonl")
    args = ap.parse_args()

    if args.results_dir:
        dirs = [args.results_dir]
    else:
        dirs = sorted(d for d in args.results_root.iterdir() if d.is_dir())
        # some runs nest outputs one level deeper (results_dir/<model_id>/events.jsonl)
        expanded = []
        for d in dirs:
            if (d / "events.jsonl").exists():
                expanded.append(d)
            else:
                expanded.extend(p.parent for p in d.glob("*/events.jsonl"))
        dirs = expanded

    for d in dirs:
        result = recompute_results_dir(d)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
