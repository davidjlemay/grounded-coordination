"""
WP-A (E3/E4): turn-matched and surface-matched PR nulls, plus the branch contrast, for the centered
H1 configuration. See docs/iclr2027/REBUTTAL_EXPERIMENT_PLAN.md, WP-A.

Configuration: final layer (xA_last.npy / xB_last.npy), center_by_scenario, PCA 0.95 per side,
truncate to common k -- exactly evaluate.py --center_by_scenario. The observed PR therefore equals
analysis_centered.json["metrics"]["PR"] for the same run, and the `row` null with seed 0 and
500 permutations equals its null_mean / null_std.

Nulls (each re-pairs whole episodes; PCA is not refit, Procrustes is refit per permutation):
  row                   any row with any row (the existing random_rotation_null)
  turn                  episode i <-> episode j != i, same turn
  turn_surface          ... j in the same surface cell (default (item, color, verb))
  turn_surface_xbranch  ... and j in the other grounding branch (gt_B_knows differs)

Each null reports, for PR and for the residual magnitude tr(Sigma): mean, std, z, p_perm, null
min/max, and `degenerate` (null std < 0.1 x the row null's std for that statistic). When degenerate,
z is null and the write-up must use p_perm. `pairing_repeat_prob` says how close the null is to a
single fixed re-pairing (the cause of degeneracy in small surface cells).

Branch contrast (E4) is reported for three centering variants, each with its own fit:
baseline_centered (primary; turns 0-1 are a clean placebo), uncentered, and all_turn_centered
(the paper's centering; leaks turns 2-3 into turns 0-1, do not use for the placebo).

Usage:
    python -m exp_1_communicative_s5.run_null_controls \
        --results_dir <run dir> --out_dir <out dir> [--n_perms 500] [--seed 0] \
        [--check_reference <run dir>/analysis_centered.json]

--check_reference compares the observed PR, k and the row null (seed 0, 500 permutations, the
settings evaluate.py used) against the stored analysis and exits with status 2 if any differs by
more than --ref_tol (default 1e-6). The check runs before the other nulls; on failure it writes
null_controls_REFERENCE_FAIL.json and stops unless --continue_on_ref_fail.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from utils.event_logger import load_events  # noqa: E402
from utils.grounding_estimator import (  # noqa: E402
    canonical_corr_null,
    center_by_scenario,
    compute_alignment_residual,
    elbow_rank_ascending,
    frame_dim_from_null,
)
from utils.null_controls import (  # noqa: E402
    DEGENERATE_STD_FRACTION,
    branch_contrast_variants,
    centered_projection,
    episode_permutation_fn,
    null_samples,
    null_z,
    pairing_repeat_prob,
    parse_surface_cell,
    row_permutation_fn,
    summarize_null,
)

NULL_NAMES = ["row", "turn", "turn_surface", "turn_surface_xbranch"]
SURFACE_CELLS = {"item_color_verb": (0, 1, 2), "item_verb": (0, 2), "item": (0,)}
# Settings grounding_metrics_from_activations used to produce the stored null (evaluate.py).
REF_N_PERMS = 500
REF_SEED = 0


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_ROOT),
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def load_run(results_dir: Path, surface_cell: str = "item_color_verb") -> Dict:
    """Load final-layer activations, events and dialogues; assert the row layout (rule 5)."""
    xA = np.load(results_dir / "xA_last.npy")
    xB = np.load(results_dir / "xB_last.npy")
    events = load_events(str(results_dir / "events.jsonl"))
    n = xA.shape[0]
    if xB.shape != xA.shape:
        raise ValueError(f"xA {xA.shape} and xB {xB.shape} differ")
    if len(events) != n:
        raise ValueError(f"events.jsonl has {len(events)} rows, activations have {n}")

    sids = np.array([e["scenario_id"] for e in events])
    turns = np.array([int(e["turn_idx"]) for e in events])

    # Row layout: scenario-major, turn-minor, row = n_turns * episode + turn.
    n_turns = int(turns.max()) + 1
    if n % n_turns != 0:
        raise ValueError(f"{n} rows is not a multiple of {n_turns} turns")
    if not np.array_equal(turns, np.tile(np.arange(n_turns), n // n_turns)):
        raise ValueError("events.jsonl is not turn-minor (turn_idx != row % n_turns)")
    blocks = sids.reshape(-1, n_turns)
    if not (blocks == blocks[:, :1]).all():
        raise ValueError("events.jsonl is not scenario-major (scenario_id changes within a block)")
    if len(np.unique(blocks[:, 0])) != blocks.shape[0]:
        raise ValueError("a scenario_id appears in more than one block")

    dialogues = {}
    with open(results_dir / "dialogues.jsonl") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                dialogues[d["scenario_id"]] = d
    missing = sorted(set(sids) - set(dialogues))
    if missing:
        raise ValueError(f"{len(missing)} scenario_ids missing from dialogues.jsonl, e.g. {missing[:3]}")

    gt_B_knows = np.array([bool(dialogues[s]["gt_B_knows"]) for s in sids])
    ev_gt = [e.get("gt_B_knows") for e in events]
    if all(v is not None for v in ev_gt) and not np.array_equal(np.array(ev_gt, dtype=bool), gt_B_knows):
        raise ValueError("gt_B_knows in events.jsonl disagrees with dialogues.jsonl")
    keep = SURFACE_CELLS[surface_cell]
    cells = np.array(["|".join(np.array(parse_surface_cell(dialogues[s]["background"],
                                                           dialogues[s]["query"]))[list(keep)])
                      for s in sids], dtype=object)
    return dict(xA=xA, xB=xB, scenario_ids=sids, turn_idx=turns, gt_B_knows=gt_B_knows,
                cells=cells, n_turns=n_turns)


def resolve_r_F(arg: str, ref: Path, xA_p, xB_p, eigvals, canonical_corrs,
                n_perms: int, seed: int) -> Dict:
    """r_F for F_hat. 'auto': stored metrics.frame_dim from `ref` (--check_reference, else
    <results_dir>/analysis_centered.json) if present, else computed. 'compute': evaluate.py's
    rule, min(null-significant, magnitude elbow), with canonical_corr_null at (n_perms, seed).
    An integer: used as given."""
    stored = None
    if ref.exists():
        with open(ref) as f:
            stored = json.load(f)["metrics"].get("frame_dim")
    if arg == "auto" and stored is not None:
        return dict(r_F=int(stored), source=str(ref), stored=stored)
    if arg in ("auto", "compute"):
        cc_null = canonical_corr_null(xA_p, xB_p, n_perms=n_perms, seed=seed)
        sig = frame_dim_from_null(canonical_corrs, cc_null["threshold"])
        elb = elbow_rank_ascending(eigvals)
        return dict(r_F=int(min(sig, elb)), source=f"computed(n_perms={n_perms},seed={seed})",
                    frame_dim_significant=int(sig), frame_dim_elbow=int(elb), stored=stored)
    return dict(r_F=int(arg), source="cli", stored=stored)


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", required=True, help="run directory (read-only)")
    p.add_argument("--out_dir", required=True, help="writes go only here")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_perms", type=int, default=500)
    p.add_argument("--n_boot", type=int, default=2000, help="episode-bootstrap replicates (E4)")
    p.add_argument("--pca_threshold", type=float, default=0.95)
    p.add_argument("--nulls", nargs="+", default=NULL_NAMES, choices=NULL_NAMES)
    p.add_argument("--surface_cell", default="item_color_verb", choices=sorted(SURFACE_CELLS),
                   help="surface stratum for the turn_surface* nulls (plan: item_color_verb; coarser "
                        "cells give more distinct re-pairings)")
    p.add_argument("--r_F", default="auto", help="'auto' | 'compute' | integer (see resolve_r_F)")
    p.add_argument("--check_reference", default=None,
                   help="analysis_centered.json to check observed PR / k / row null against")
    p.add_argument("--ref_tol", type=float, default=1e-6)
    p.add_argument("--continue_on_ref_fail", action="store_true",
                   help="run the remaining nulls even if --check_reference fails (exit code is still 2)")
    p.add_argument("--skip_branch_contrast", action="store_true")
    args = p.parse_args(argv)

    t_start = time.time()
    rdir, out_dir = Path(args.results_dir).resolve(), Path(args.out_dir).resolve()
    if out_dir == rdir or rdir in out_dir.parents:
        raise SystemExit("--out_dir must not be inside --results_dir (run directories are read-only)")
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: Dict[str, float] = {}

    t0 = time.time()
    run = load_run(rdir, args.surface_cell)
    n, d = run["xA"].shape
    sids, turns = run["scenario_ids"], run["turn_idx"]
    print(f"Loaded {n} rows, d={d}, {n // run['n_turns']} episodes x {run['n_turns']} turns", flush=True)

    # --- Centered configuration, exactly as evaluate.py --center_by_scenario ---
    xA_c = center_by_scenario(run["xA"], list(sids))
    xB_c = center_by_scenario(run["xB"], list(sids))
    res = compute_alignment_residual(xA_c, xB_c, args.pca_threshold)
    xA_p, xB_p, k = centered_projection(xA_c, xB_c, sids, args.pca_threshold, center=False)
    del xA_c, xB_c
    assert k == res["k"]
    observed_PR = float(res["PR"])
    observed_trace = float(np.trace(res["Sigma"]))
    timings["load_center_pca"] = time.time() - t0
    print(f"Centered PCA k={k}; observed PR={observed_PR:.6f} tr(Sigma)={observed_trace:.6f}", flush=True)

    t0 = time.time()
    ref_for_r_F = Path(args.check_reference) if args.check_reference else rdir / "analysis_centered.json"
    rf = resolve_r_F(args.r_F, ref_for_r_F, xA_p, xB_p, res["eigvals"], res["canonical_corrs"],
                     args.n_perms, args.seed)
    r_F = rf["r_F"]
    timings["r_F"] = time.time() - t0
    print(f"r_F={r_F} ({rf['source']})", flush=True)

    # --- Nulls ---
    strata = dict(row=None, turn=dict(),
                  turn_surface=dict(strata=run["cells"]),
                  turn_surface_xbranch=dict(strata=run["cells"], require_differ=run["gt_B_knows"]))
    sampling = dict(
        row="row shuffle (rng.permutation)",
        turn="episode derangement, turn fixed",
        turn_surface=f"episode derangement within {args.surface_cell} cell, turn fixed",
        turn_surface_xbranch=(f"other-branch episode within {args.surface_cell} cell, balanced with "
                              "replacement, turn fixed"),
    )
    specs = {}
    for name in NULL_NAMES:
        if name == "row":
            specs[name] = (row_permutation_fn(n), 0, None)
        else:
            fn, n_unp = episode_permutation_fn(sids, turns, **strata[name])
            specs[name] = (fn, n_unp, pairing_repeat_prob(sids, turns, **strata[name]))
    samples: Dict[str, Dict] = {}

    # Reference check first (row null at the stored settings), so a mismatch stops the job
    # before the other nulls spend hours.
    exit_code = 0
    ref_check = None
    if args.check_reference:
        with open(args.check_reference) as f:
            ref = json.load(f)["metrics"]
        t0 = time.time()
        row_s = null_samples(xA_p, xB_p, row_permutation_fn(n), REF_N_PERMS, REF_SEED)
        timings["reference_row_null"] = time.time() - t0
        row_mean, row_std = float(np.mean(row_s["pr"])), float(np.std(row_s["pr"]))  # == pr_null
        if args.n_perms == REF_N_PERMS and args.seed == REF_SEED:
            samples["row"] = row_s
            timings["null_row"] = timings["reference_row_null"]
        diffs = dict(PR=abs(observed_PR - ref["PR"]), null_mean=abs(row_mean - ref["null_mean"]),
                     null_std=abs(row_std - ref["null_std"]))
        ok = all(v <= args.ref_tol for v in diffs.values()) and int(ref["k"]) == int(k)
        ref_check = dict(
            path=str(Path(args.check_reference).resolve()), n_perms=REF_N_PERMS, seed=REF_SEED,
            tol=args.ref_tol, passed=bool(ok),
            computed=dict(PR=observed_PR, null_mean=row_mean, null_std=row_std, k=int(k),
                          z=null_z(observed_PR, row_mean, row_std)),
            stored=dict(PR=ref["PR"], null_mean=ref["null_mean"], null_std=ref["null_std"],
                        k=int(ref["k"]), z=null_z(ref["PR"], ref["null_mean"], ref["null_std"]),
                        frame_dim=ref.get("frame_dim")),
            abs_diff=diffs,
        )
        print(f"Reference check: {'PASS' if ok else 'FAIL'} abs_diff={diffs} "
              f"k={k} vs stored {ref['k']}  ({timings['reference_row_null']:.1f}s)", flush=True)
        if not ok:
            exit_code = 2
            if not args.continue_on_ref_fail:
                fail_path = out_dir / "null_controls_REFERENCE_FAIL.json"
                with open(fail_path, "w") as f:
                    json.dump(dict(observed_PR=observed_PR, k=int(k), r_F=int(r_F),
                                   meta=dict(git_sha=_git_sha(), args=vars(args),
                                             reference_check=ref_check, timings_s=timings)), f, indent=2)
                print(f"Reference check failed; wrote {fail_path} and stopped "
                      f"(--continue_on_ref_fail to run the other nulls anyway).", flush=True)
                return exit_code

    # Row null is always computed: it is the reference scale for the degeneracy flag.
    run_names = ["row"] + [nm for nm in args.nulls if nm != "row"]
    for name in run_names:
        if name in samples:
            continue
        t0 = time.time()
        samples[name] = null_samples(xA_p, xB_p, specs[name][0], args.n_perms, args.seed)
        timings[f"null_{name}"] = time.time() - t0

    row_std = {st: float(np.std(samples["row"][st])) for st in ("pr", "trace")}
    nulls: Dict[str, Dict] = {}
    for name in run_names:
        _, n_unp, rep = specs[name]
        s_pr = summarize_null(observed_PR, samples[name]["pr"], None if name == "row" else row_std["pr"])
        s_tr = summarize_null(observed_trace, samples[name]["trace"],
                              None if name == "row" else row_std["trace"])
        if name == "row":
            s_pr["degenerate"] = s_tr["degenerate"] = False
        nulls[name] = dict(
            # plan schema (PR): z is None when degenerate -- use p_perm then
            mean=s_pr["mean"], std=s_pr["std"], z=s_pr["z"], n_unpaired=int(n_unp),
            p_perm=s_pr["p_perm"], null_min=s_pr["null_min"], null_max=s_pr["null_max"],
            degenerate=s_pr["degenerate"], z_raw=s_pr["z_raw"],
            trace=s_tr,
            std_ratio_to_row=s_pr["std"] / row_std["pr"] if row_std["pr"] > 0 else None,
            std_ratio_to_turn=(s_pr["std"] / float(np.std(samples["turn"]["pr"]))
                               if "turn" in samples and np.std(samples["turn"]["pr"]) > 0 else None),
            pairing_repeat_prob=None if rep is None else rep["repeat_prob"],
            n_forced_or_unpaired=None if rep is None else rep["n_forced_or_unpaired"],
            n_perms=args.n_perms, sampling=sampling[name],
        )
        z_txt = "None(degenerate)" if s_pr["z"] is None else f"{s_pr['z']:.3f}"
        tz = "None(degenerate)" if s_tr["z"] is None else f"{s_tr['z']:.3f}"
        print(f"null {name:22s} PR mean={s_pr['mean']:.4f} std={s_pr['std']:.4f} z={z_txt} "
              f"p={s_pr['p_perm']:.4f} [{s_pr['null_min']:.4f},{s_pr['null_max']:.4f}] | "
              f"tr z={tz} p={s_tr['p_perm']:.4f} | n_unpaired={n_unp} "
              f"repeat={nulls[name]['pairing_repeat_prob']}  ({timings[f'null_{name}']:.1f}s)", flush=True)

    # --- E4: branch contrast, three centering variants, each with its own fit ---
    bc_out = None
    if not args.skip_branch_contrast:
        t0 = time.time()
        variants = branch_contrast_variants(run["xA"], run["xB"], sids, turns,
                                            unresolved=~run["gt_B_knows"], r_F=r_F,
                                            pca_threshold=args.pca_threshold, n_boot=args.n_boot,
                                            seed=args.seed)
        timings["branch_contrast"] = time.time() - t0
        primary = variants["baseline_centered"]
        bc_out = dict(
            primary="baseline_centered",
            turn=primary["turn"], out_F=primary["out_F"], in_F=primary["in_F"],
            F_hat_definition="per variant: min(r_F, k) smallest-eigenvalue eigenvectors of "
                             "delta^T delta / n (all rows of that variant's fit)",
            diff_definition="unresolved (gt_B_knows=False) - resolved (gt_B_knows=True)",
            placebo_turns=[0, 1],
            variants=variants,
        )

    n_cells = len(np.unique(run["cells"]))
    cell_branches: Dict[str, set] = {}
    for c, b in zip(run["cells"], run["gt_B_knows"]):
        cell_branches.setdefault(c, set()).add(bool(b))
    meta = dict(
        git_sha=_git_sha(), args=vars(args), wall_clock_s=None, timings_s=timings,
        n_rows=int(n), n_episodes=int(n // run["n_turns"]), n_turns=int(run["n_turns"]), d=int(d),
        k=int(k), r_F_info=rf, observed_trace=observed_trace,
        surface_cell=args.surface_cell, n_cells=n_cells,
        n_cells_both_branches=int(sum(len(v) == 2 for v in cell_branches.values())),
        n_unpaired_unit="episodes",
        degenerate_rule=f"null std < {DEGENERATE_STD_FRACTION} x row-null std (same statistic); "
                        "z reported as null, use p_perm",
        p_perm_definition="(1 + #{null <= observed}) / (1 + n_perms); small = real pairing lower",
        pairing_convention="B row r paired with A row perm[r] (as random_rotation_null)",
        omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
    )
    if ref_check is not None:
        meta["reference_check"] = ref_check
    meta["wall_clock_s"] = time.time() - t_start
    out = dict(observed_PR=observed_PR, k=int(k), r_F=int(r_F), nulls=nulls,
               branch_contrast=bc_out, meta=meta)
    out_path = out_dir / "null_controls.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path} ({meta['wall_clock_s']:.1f}s)", flush=True)

    if bc_out is not None:
        print("Branch contrast (unresolved - resolved), 95% episode-bootstrap CI:")
        for vname, b_all in bc_out["variants"].items():
            print(f" [{b_all['label']}] k={b_all['k']} r_F={b_all['r_F']}")
            for blk in ("out_F", "in_F"):
                b = b_all[blk]
                for i, tt in enumerate(b_all["turn"]):
                    print(f"  {blk:5s} turn {tt}: res={b['resolved'][i]:.4f} unres={b['unresolved'][i]:.4f} "
                          f"diff={b['diff'][i]:+.4f} [{b['ci_lo'][i]:+.4f}, {b['ci_hi'][i]:+.4f}]")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
