"""
Cross-model pairing (rebuttal E5, WP-D): does the centered frame survive when the Director and the
Follower come from *different* models?

Director activations (xA_last.npy) come from run X, Follower activations (xB_last.npy) from run Y,
on the same episodes. Shared weights can't explain a frame that survives this pairing.

The configuration mirrors `evaluate.py --center_by_scenario` exactly:
    center_by_scenario per side -> pca_filter(0.95) per side -> truncate both to the common k
    -> orthogonal Procrustes -> PR of the residual covariance
    -> row-shuffle null via grounding_estimator.random_rotation_null (seed, n_perms)
r_F is computed as in grounding_metrics_from_activations: min(frame_dim_from_null on the
canonical-correlation permutation null, elbow_rank_ascending on the residual eigenvalues).
Added here: the turn-matched null (episodes re-paired within each turn; WP-A's episode_permutation).

z convention: z = (null_mean - PR) / null_std, so z > 0 means the real pairing is better aligned
than chance (matches the paper's z = 3.24 for Qwen2.5-32B: null 3.472 +- 0.200).

Modes
-----
Single pair:
    python -m exp_1_communicative_s5.run_cross_model --dir_X RUN_X --dir_Y RUN_Y --out_dir OUT
    [--check_reference]            # diagonal only: compare against RUN_X/analysis_centered.json
    [--y_array xB_context_end_L19.npy]   # smoke-test override of the Follower array
Pairs (sequential, then aggregate):
    --pairs_file F     # lines "dir_X dir_Y [name_X name_Y]"; '#' comments; $VARS expanded
    --run_dirs_file F  # lines "dir [name [reference_json]]"; all N*N ordered pairs (X-major)
    [--pair_index i]   # run only pair i (SLURM job array); no aggregation
Aggregate only:
    --aggregate --out_dir OUT [--run_dirs_file F | --pairs_file F]  # reads OUT/pairs/*.json

Outputs (only under --out_dir): pairs/<name_X>__<name_Y>.json per pair; cross_model.json and
cross_model_heatmap.png on aggregation.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from gen import procrustes  # noqa: E402  (same function grounding_estimator uses)
from utils.event_logger import load_events  # noqa: E402
from utils.grounding_estimator import (  # noqa: E402
    canonical_correlations,
    canonical_corr_null,
    center_by_scenario,
    elbow_rank_ascending,
    frame_dim_from_null,
    participation_ratio,
    pca_filter,
    random_rotation_null,
)


# --- _compat: delete at merge, use utils.null_controls ---
# Local copy of WP-A's shared interface (REBUTTAL_EXPERIMENT_PLAN.md, WP-A "Shared interface"),
# identical signatures. Used only if utils.null_controls is not importable.
def _compat_episode_permutation(scenario_ids: np.ndarray, turn_idx: np.ndarray, rng: np.random.Generator,
                                strata: np.ndarray | None = None,
                                require_differ: np.ndarray | None = None,
                                ) -> tuple[np.ndarray, int]:
    """Row index array that re-pairs whole episodes, keeping each row's turn fixed.
    Returns (perm, n_unpaired).

    Episode-level labels for `strata` / `require_differ` are taken from each episode's first row.
    Without `require_differ`, partners are a uniform random cyclic permutation (Sattolo) of the
    episodes within each stratum, so every episode gets j != i and the map is a bijection.
    With `require_differ`, j is drawn uniformly (with replacement) from the stratum's episodes
    whose label differs. An episode with no eligible partner keeps its own pairing and is
    counted in n_unpaired. If partner j lacks turn t, the row keeps its own pairing.
    """
    sids = np.asarray(scenario_ids)
    tix = np.asarray(turn_idx)
    n = len(sids)
    episodes, first_row = np.unique(sids, return_index=True)
    order = np.argsort(first_row)
    episodes, first_row = episodes[order], first_row[order]
    ep_index = {e: i for i, e in enumerate(episodes)}
    row_of = {(ep_index[s], int(t)): r for r, (s, t) in enumerate(zip(sids, tix))}
    n_ep = len(episodes)
    ep_stratum = np.zeros(n_ep, dtype=object) if strata is None else np.asarray(strata, dtype=object)[first_row]
    ep_label = None if require_differ is None else np.asarray(require_differ, dtype=object)[first_row]

    partner = np.arange(n_ep)
    n_unpaired = 0
    for s in list(dict.fromkeys(ep_stratum.tolist())):
        members = np.flatnonzero(ep_stratum == s)
        if ep_label is None:
            if len(members) < 2:
                n_unpaired += len(members)
                continue
            shuffled = members[rng.permutation(len(members))]
            partner[shuffled] = np.roll(shuffled, -1)
        else:
            for i in members:
                eligible = members[ep_label[members] != ep_label[i]]
                if len(eligible) == 0:
                    n_unpaired += 1
                    continue
                partner[i] = eligible[rng.integers(len(eligible))]

    perm = np.arange(n)
    for r in range(n):
        j = partner[ep_index[sids[r]]]
        perm[r] = row_of.get((int(j), int(tix[r])), r)
    return perm, int(n_unpaired)


def _compat_pr_null(xA_p: np.ndarray, xB_p: np.ndarray, perm_fn, n_perms: int, seed: int) -> tuple[float, float]:
    """PR null mean/std; perm_fn(rng) -> perm. With perm_fn = row shuffle it must equal
    grounding_estimator.random_rotation_null exactly for the same seed."""
    rng = np.random.default_rng(seed)
    n = xA_p.shape[0]
    prs = []
    for _ in range(n_perms):
        perm = perm_fn(rng)
        _, delta = procrustes(xA_p[perm], xB_p)
        Sigma = delta.T @ delta / n
        prs.append(participation_ratio(Sigma))
    return float(np.mean(prs)), float(np.std(prs))


try:
    from utils.null_controls import episode_permutation, pr_null  # noqa: E402
    NULL_CONTROLS_SOURCE = "utils.null_controls"
except ImportError:
    episode_permutation, pr_null = _compat_episode_permutation, _compat_pr_null
    NULL_CONTROLS_SOURCE = "_compat"
# --- end _compat ---


# ---------------------------------------------------------------------------
# Loading and row-order checks
# ---------------------------------------------------------------------------

def model_name(run_dir: str) -> str:
    """'Qwen_Qwen2.5-32B-Instruct_10921597' -> 'Qwen2.5-32B-Instruct' (org prefix, job id dropped)."""
    base = Path(run_dir.rstrip("/")).name
    parts = base.split("_")
    if len(parts) >= 3 and parts[-1].isdigit():
        return "_".join(parts[1:-1])
    return base


def load_row_keys(run_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    events = load_events(str(Path(run_dir) / "events.jsonl"))
    sids = np.array([e["scenario_id"] for e in events])
    tix = np.array([int(e["turn_idx"]) for e in events])
    return sids, tix


def assert_same_row_order(dir_X: str, keys_X, dir_Y: str, keys_Y) -> None:
    (sX, tX), (sY, tY) = keys_X, keys_Y
    if len(sX) != len(sY):
        sys.exit(f"ABORT: row-order mismatch: {dir_X}/events.jsonl has {len(sX)} rows, "
                 f"{dir_Y}/events.jsonl has {len(sY)}. Cross-model pairing needs identical rows.")
    bad = np.flatnonzero((sX != sY) | (tX != tY))
    if len(bad):
        i = int(bad[0])
        sys.exit(f"ABORT: row-order mismatch between runs at {len(bad)} rows; first at row {i}: "
                 f"X=({sX[i]}, turn {tX[i]}) vs Y=({sY[i]}, turn {tY[i]}).\n  X={dir_X}\n  Y={dir_Y}")


def assert_layout(sids: np.ndarray, tix: np.ndarray) -> int:
    """Plan §1 rule 5: scenario-major, turn-minor (row = T*episode + turn). Returns T."""
    _, first = np.unique(sids, return_index=True)
    n_ep = len(first)
    if len(sids) % n_ep:
        sys.exit(f"ABORT: {len(sids)} rows not divisible by {n_ep} episodes")
    T = len(sids) // n_ep
    ep_order = sids[np.sort(first)]
    exp_s = np.repeat(ep_order, T)
    exp_t = np.tile(np.arange(T), n_ep)
    if not (np.array_equal(sids, exp_s) and np.array_equal(tix, exp_t)):
        sys.exit("ABORT: events.jsonl is not scenario-major/turn-minor with a fixed turn count")
    return T


def resolve_array(run_dir: str, default: str, override: Optional[str]) -> Path:
    if override is None:
        return Path(run_dir) / default
    p = Path(override)
    return p if p.is_absolute() else Path(run_dir) / p


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def cross_model_pair(xA: np.ndarray, xB: np.ndarray, sids: np.ndarray, tix: np.ndarray,
                     n_perms: int, seed: int, pca_threshold: float = 0.95) -> Dict:
    """Centered H1 test with Director rows xA (model X) and Follower rows xB (model Y)."""
    timings = {}
    t0 = time.time()
    xA_c = center_by_scenario(xA, sids.tolist())
    xB_c = center_by_scenario(xB, sids.tolist())
    xA_p, kA = pca_filter(xA_c, pca_threshold)
    xB_p, kB = pca_filter(xB_c, pca_threshold)
    k = min(xA_p.shape[1], xB_p.shape[1])
    xA_p, xB_p = xA_p[:, :k], xB_p[:, :k]
    timings["pca_s"] = time.time() - t0

    n = xA_p.shape[0]
    _, delta = procrustes(xA_p, xB_p)
    eigvals = np.linalg.eigvalsh(delta.T @ delta / n)
    PR = participation_ratio(eigvals)
    cc = canonical_correlations(xA_p, xB_p)

    t0 = time.time()
    row_mean, row_std = random_rotation_null(xA_p, xB_p, n_perms, seed)
    timings["row_null_s"] = time.time() - t0

    t0 = time.time()
    unpaired = []

    def turn_perm(rng):
        perm, n_unp = episode_permutation(sids, tix, rng)
        unpaired.append(n_unp)
        return perm

    turn_mean, turn_std = pr_null(xA_p, xB_p, turn_perm, n_perms, seed)
    timings["turn_null_s"] = time.time() - t0

    # r_F exactly as grounding_metrics_from_activations (same seed / n_perms).
    t0 = time.time()
    cc_null = canonical_corr_null(xA_p, xB_p, n_perms=n_perms, seed=seed)
    r_F_sig = frame_dim_from_null(cc, cc_null["threshold"])
    r_F_elbow = elbow_rank_ascending(eigvals)
    timings["cc_null_s"] = time.time() - t0

    def z(m, s):
        return float((m - PR) / s) if s > 0 else float("nan")

    return dict(
        PR=float(PR), k=int(k), k_X=int(kA), k_Y=int(kB),
        r_F=int(min(r_F_sig, r_F_elbow)), frame_dim_significant=int(r_F_sig), frame_dim_elbow=int(r_F_elbow),
        canonical_corrs_top10=cc[:10].tolist(),
        nulls=dict(
            row=dict(mean=row_mean, std=row_std, z=z(row_mean, row_std)),
            turn=dict(mean=turn_mean, std=turn_std, z=z(turn_mean, turn_std),
                      n_unpaired=int(max(unpaired)) if unpaired else 0),
        ),
        z_row=z(row_mean, row_std), z_turn=z(turn_mean, turn_std),
        timings=timings,
    )


def check_reference(result: Dict, ref_path: Path, tol: float = 1e-6) -> Dict:
    """Diagonal (X == Y) must reproduce evaluate.py --center_by_scenario's stored metrics."""
    with open(ref_path) as f:
        m = json.load(f)["metrics"]
    rows = []
    pairs = [("PR", result["PR"], m["PR"]), ("k", result["k"], m["k"]),
             ("null_mean", result["nulls"]["row"]["mean"], m["null_mean"]),
             ("null_std", result["nulls"]["row"]["std"], m["null_std"])]
    if "frame_dim" in m:
        pairs.append(("r_F", result["r_F"], m["frame_dim"]))
    ok = True
    for name, ours, ref in pairs:
        diff = abs(float(ours) - float(ref))
        good = diff <= tol * max(1.0, abs(float(ref)))
        ok &= good
        rows.append(dict(name=name, ours=ours, reference=ref, abs_diff=diff, ok=bool(good)))
    ref_z = (m["null_mean"] - m["PR"]) / m["null_std"]
    return dict(reference=str(ref_path), tol=tol, passed=bool(ok), checks=rows,
                z_row_reference=float(ref_z), z_row_ours=result["z_row"])


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(_ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def run_pair(dir_X: str, dir_Y: str, name_X: str, name_Y: str, out_dir: Path, args,
             reference_json: Optional[str] = None) -> Dict:
    t_start = time.time()
    print(f"=== pair X={name_X} (Director) x Y={name_Y} (Follower) ===", flush=True)
    keys_X, keys_Y = load_row_keys(dir_X), load_row_keys(dir_Y)
    assert_same_row_order(dir_X, keys_X, dir_Y, keys_Y)
    sids, tix = keys_X
    T = assert_layout(sids, tix)

    pA = resolve_array(dir_X, "xA_last.npy", args.x_array)
    pB = resolve_array(dir_Y, "xB_last.npy", args.y_array)
    xA, xB = np.load(pA), np.load(pB)
    for p, x in ((pA, xA), (pB, xB)):
        if x.shape[0] != len(sids):
            sys.exit(f"ABORT: {p} has {x.shape[0]} rows, events.jsonl has {len(sids)}")
    print(f"  xA {pA.name} {xA.shape} {xA.dtype} | xB {pB.name} {xB.shape} {xB.dtype} | T={T}", flush=True)

    res = cross_model_pair(xA, xB, sids, tix, args.n_perms, args.seed)
    print(f"  PR={res['PR']:.4f} k={res['k']} (k_X={res['k_X']}, k_Y={res['k_Y']}) r_F={res['r_F']} | "
          f"row null {res['nulls']['row']['mean']:.4f}+-{res['nulls']['row']['std']:.4f} z={res['z_row']:.2f} | "
          f"turn null {res['nulls']['turn']['mean']:.4f}+-{res['nulls']['turn']['std']:.4f} "
          f"z={res['z_turn']:.2f} (n_unpaired={res['nulls']['turn']['n_unpaired']})", flush=True)

    out = dict(name_X=name_X, name_Y=name_Y, dir_X=str(dir_X), dir_Y=str(dir_Y),
               x_array=str(pA), y_array=str(pB), diagonal=bool(Path(dir_X).resolve() == Path(dir_Y).resolve()
                                                               and args.x_array is None and args.y_array is None),
               **res)
    if args.check_reference:
        if not out["diagonal"]:
            print("  --check_reference skipped: not a diagonal pair (X != Y or array override)")
        else:
            ref = Path(reference_json or args.reference_json or Path(dir_X) / "analysis_centered.json")
            if not ref.exists():
                print(f"  WARNING: --check_reference: {ref} not found; diagonal left unchecked", flush=True)
                out["reference_check"] = dict(reference=str(ref), passed=None, reason="reference file missing")
            else:
                out["reference_check"] = check_reference(res, ref)
                rc = out["reference_check"]
                print(f"  reference check {'PASSED' if rc['passed'] else 'FAILED'} "
                      f"(z_row ours={rc['z_row_ours']:.4f}, ref={rc['z_row_reference']:.4f}): "
                      + ", ".join(f"{c['name']} ours={c['ours']} ref={c['reference']} d={c['abs_diff']:.2e}"
                                  for c in rc["checks"]), flush=True)
    out["meta"] = dict(git_sha=git_sha(), args=vars(args), wall_clock_s=time.time() - t_start,
                       n_rows=int(len(sids)), k=res["k"], null_controls_source=NULL_CONTROLS_SOURCE)

    pdir = out_dir / "pairs"
    pdir.mkdir(parents=True, exist_ok=True)
    path = pdir / f"{name_X}__{name_Y}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  wrote {path} ({out['meta']['wall_clock_s']:.1f}s)", flush=True)
    if args.check_reference and out.get("reference_check", {}).get("passed") is False:
        sys.exit("ABORT: diagonal does not reproduce analysis_centered.json")
    return out


# ---------------------------------------------------------------------------
# Pair lists and aggregation
# ---------------------------------------------------------------------------

def _lines(path: str) -> List[List[str]]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                out.append([os.path.expandvars(tok) for tok in line.split()])
    return out


def build_pairs(args) -> Tuple[List[Tuple[str, str, str, str, Optional[str]]], List[str]]:
    """Returns ([(dir_X, dir_Y, name_X, name_Y, reference_json_or_None), ...], model order).

    run_dirs_file lines: "dir [name [reference_json]]"; reference_json is used only on the
    diagonal and defaults to dir/analysis_centered.json.
    """
    if args.run_dirs_file:
        runs = [(t[0], t[1] if len(t) > 1 else model_name(t[0]), t[2] if len(t) > 2 else None)
                for t in _lines(args.run_dirs_file)]
        pairs = [(dx, dy, nx, ny, rx if dx == dy else None) for dx, nx, rx in runs for dy, ny, _ in runs]
        return pairs, [n for _, n, _ in runs]
    pairs = []
    for t in _lines(args.pairs_file):
        nx = t[2] if len(t) > 2 else model_name(t[0])
        ny = t[3] if len(t) > 3 else model_name(t[1])
        pairs.append((t[0], t[1], nx, ny, None))
    order = list(dict.fromkeys([p[2] for p in pairs] + [p[3] for p in pairs]))
    return pairs, order


def aggregate(out_dir: Path, order: Optional[List[str]] = None) -> Dict:
    results = {}
    for p in sorted((out_dir / "pairs").glob("*.json")):
        with open(p) as f:
            r = json.load(f)
        results[(r["name_X"], r["name_Y"])] = r
    if not results:
        sys.exit(f"ABORT: no pair JSONs under {out_dir / 'pairs'}")
    if order is None:
        order = list(dict.fromkeys([a for a, _ in results] + [b for _, b in results]))
    N = len(order)
    fields = ["z_row", "z_turn", "k", "r_F", "PR", "row_null_mean", "row_null_std",
              "turn_null_mean", "turn_null_std", "turn_n_unpaired"]
    mats = {f: [[None] * N for _ in range(N)] for f in fields}
    for i, nx in enumerate(order):
        for j, ny in enumerate(order):
            r = results.get((nx, ny))
            if r is None:
                continue
            vals = dict(z_row=r["z_row"], z_turn=r["z_turn"], k=r["k"], r_F=r["r_F"], PR=r["PR"],
                        row_null_mean=r["nulls"]["row"]["mean"], row_null_std=r["nulls"]["row"]["std"],
                        turn_null_mean=r["nulls"]["turn"]["mean"], turn_null_std=r["nulls"]["turn"]["std"],
                        turn_n_unpaired=r["nulls"]["turn"]["n_unpaired"])
            for f in fields:
                mats[f][i][j] = vals[f]
    missing = [(nx, ny) for nx in order for ny in order if (nx, ny) not in results]
    out = dict(models=order, rows="Director model X", cols="Follower model Y", matrices=mats,
               missing_pairs=missing,
               meta=dict(git_sha=git_sha(), n_pairs=len(results),
                         reference_checks={f"{a}__{b}": r["reference_check"]["passed"]
                                           for (a, b), r in results.items() if "reference_check" in r}))
    with open(out_dir / "cross_model.json", "w") as f:
        json.dump(out, f, indent=2)
    plot_heatmap(out, out_dir / "cross_model_heatmap.png")
    print(f"Aggregated {len(results)} pairs -> {out_dir / 'cross_model.json'}; missing={missing}")
    return out


def plot_heatmap(agg: Dict, path: Path) -> None:
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.colors import TwoSlopeNorm  # noqa: PLC0415

    names = agg["models"]
    N = len(names)
    mats = [("z_turn", "z, turn-matched null"), ("z_row", "z, row-shuffle null")]
    arrs = [np.array([[np.nan if v is None else v for v in row] for row in agg["matrices"][f]], float)
            for f, _ in mats]
    finite = np.concatenate([a[np.isfinite(a)] for a in arrs]) if any(np.isfinite(a).any() for a in arrs) else np.array([0.0])
    # Color saturates at |z| = 10 so the decision region around z = 2 stays readable; cell text has the value.
    lim = min(10.0, max(3.0, float(np.abs(finite).max())))
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#dddddd")

    fig, axes = plt.subplots(1, 2, figsize=(5.0 + 2.2 * N, 1.6 + 0.9 * N), constrained_layout=True)
    for ax, (f, title), a in zip(axes, mats, arrs):
        im = ax.imshow(np.ma.masked_invalid(a), cmap=cmap, norm=norm)
        ax.set_xticks(range(N), names, rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(N), names, fontsize=8)
        ax.set_xlabel("Follower (xB) model Y")
        ax.set_ylabel("Director (xA) model X")
        ax.set_title(title, fontsize=10)
        k = agg["matrices"]["k"]
        for i in range(N):
            for j in range(N):
                if np.isfinite(a[i, j]):
                    txt = f"{a[i, j]:.2f}\nk={k[i][j]}"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                            color="white" if abs(a[i, j]) > 0.6 * lim else "black")
                    if i == j:
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=1.2, ec="#333333"))
    fig.colorbar(im, ax=axes, shrink=0.8, extend="both", label="z = (null mean - PR) / null SD  (2 = threshold)")
    fig.suptitle("Cross-model pairing, centered H1 test (diagonal boxed = same model)", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Heatmap -> {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Cross-model pairing (E5): Director from X, Follower from Y")
    ap.add_argument("--dir_X", help="Run dir supplying the Director (xA_last.npy)")
    ap.add_argument("--dir_Y", help="Run dir supplying the Follower (xB_last.npy)")
    ap.add_argument("--name_X"); ap.add_argument("--name_Y")
    ap.add_argument("--pairs_file", help="Lines: dir_X dir_Y [name_X name_Y]")
    ap.add_argument("--run_dirs_file", help="Lines: dir [name]; expands to all ordered pairs, X-major")
    ap.add_argument("--pair_index", type=int, default=None, help="Run only this pair (job array)")
    ap.add_argument("--aggregate", action="store_true", help="Only build cross_model.json + heatmap")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_perms", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check_reference", action="store_true",
                    help="Diagonal pairs: assert PR/k/null match analysis_centered.json (abort if not)")
    ap.add_argument("--reference_json", default=None,
                    help="Override analysis_centered.json location (e.g. Qwen2.5-72B's lives in $SCRATCH)")
    ap.add_argument("--x_array", default=None, help="Override Director array (relative to dir_X or absolute)")
    ap.add_argument("--y_array", default=None, help="Override Follower array (relative to dir_Y or absolute)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dir_X or args.dir_Y:
        if not (args.dir_X and args.dir_Y):
            ap.error("--dir_X and --dir_Y go together")
        nx = args.name_X or model_name(args.dir_X)
        ny = args.name_Y or model_name(args.dir_Y)
        if args.y_array:
            ny = f"{ny}[{Path(args.y_array).stem}]"
        if args.x_array:
            nx = f"{nx}[{Path(args.x_array).stem}]"
        run_pair(args.dir_X, args.dir_Y, nx, ny, out_dir, args)
        return

    if not (args.pairs_file or args.run_dirs_file):
        ap.error("give --dir_X/--dir_Y, --pairs_file, or --run_dirs_file")
    pairs, order = build_pairs(args)
    if args.aggregate:
        aggregate(out_dir, order)
        return
    if args.pair_index is not None:
        if not 0 <= args.pair_index < len(pairs):
            sys.exit(f"ABORT: pair_index {args.pair_index} out of range (0..{len(pairs) - 1})")
        dx, dy, nx, ny, ref = pairs[args.pair_index]
        run_pair(dx, dy, nx, ny, out_dir, args, ref)
        return
    for p in pairs:
        dx, dy, nx, ny, ref = p
        run_pair(dx, dy, nx, ny, out_dir, args, ref)
    aggregate(out_dir, order)


if __name__ == "__main__":
    main()
