"""WP-B sweeps (rebuttal plan E1, E6-gamma, E8) on one archived run directory.

E1   PCA-threshold sweep: pca_threshold in {0.90, 0.95, 0.99} x {pooled, centered}, final layer
     (xA_last / xB_last). Per row: k, r_F (significant / elbow / final), PR, row-shuffle null
     mean/SD, z = (null_mean - PR) / null_std, and C1-C3 with r_eff taken at that row's threshold.
E6-g Separation margin gamma_hat from the disagreement-conditioned canonical correlations over the
     k - r_F non-frame ranks, and n_needed(C2) recomputed with gamma_hat in the denominator, as
     App. A.8 writes the bound: ceil((r_eff + log(1/alpha)) / (gamma^2 eta^2)).
E8   --layers_sweep: every x{A,B}_{answer,context_end}_L*.npy pair in the run directory, centered,
     threshold 0.95 (one row each).

Everything statistical goes through the existing estimator: the row is exactly what
evaluate.run_full_analysis computes (same loading, same center_by_scenario, same call to
grounding_metrics_from_activations), with pca_threshold / null_perms / n_boot exposed. The only
re-implemented piece is the C1-C3 sample bound, because utils.subspace_id.check_identifiability_
conditions hard-codes pca_filter(xA, 0.95) for r_eff. Here r_eff is computed with the identical
formula at each row's threshold, and at 0.95 it is asserted equal to check_identifiability_conditions.

--check_reference asserts that the final-layer 0.95 rows reproduce the run directory's stored
analysis.json / analysis_centered.json `metrics` (requires --seed 0 --n_perms 500) and exits
nonzero on mismatch. sweeps.json is written either way.

Writes only to --out_dir/sweeps.json. The run directory is read-only.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from utils.event_logger import load_events  # noqa: E402
from utils.grounding_estimator import (  # noqa: E402
    canonical_correlations,
    center_by_scenario,
    grounding_metrics_from_activations,
)
from utils.subspace_id import check_identifiability_conditions  # noqa: E402

ETA = 0.1
ALPHA = 0.05
REFERENCE_THRESHOLD = 0.95
REFERENCE_KEYS_FLOAT = ("PR", "null_mean", "null_std")
REFERENCE_KEYS_INT = ("k", "frame_dim", "frame_dim_significant", "frame_dim_elbow")
LAYER_FILE_RE = re.compile(r"^xA_(answer|context_end)_L(\d+)\.npy$")


# ---------------------------------------------------------------------------
# Loading (mirrors evaluate.run_full_analysis) + row-layout assertion (plan §1 rule 5)
# ---------------------------------------------------------------------------

def load_run_metadata(rdir: Path) -> Tuple[List[str], List[str], List[Dict]]:
    """events.npy labels (exactly what evaluate.py feeds the estimator) and scenario ids from
    events.jsonl, with the scenario-major / turn-minor row layout asserted, not assumed."""
    event_labels = np.load(rdir / "events.npy", allow_pickle=True).tolist()
    events_log = load_events(str(rdir / "events.jsonl"))
    if len(events_log) != len(event_labels):
        raise AssertionError(f"events.jsonl has {len(events_log)} rows, events.npy {len(event_labels)}")
    jsonl_types = [e["event_type"] for e in events_log]
    if jsonl_types != list(event_labels):
        raise AssertionError("events.npy labels differ from events.jsonl event_type")

    sids = [e["scenario_id"] for e in events_log]
    turns = np.array([int(e["turn_idx"]) for e in events_log])
    n_turns = int(turns.max()) + 1
    n = len(events_log)
    if n % n_turns != 0:
        raise AssertionError(f"{n} rows is not a multiple of n_turns={n_turns}")
    if not np.array_equal(turns, np.tile(np.arange(n_turns), n // n_turns)):
        raise AssertionError("turn_idx is not turn-minor (row = n_turns*episode + turn)")
    blocks = np.array(sids).reshape(-1, n_turns)
    if not (blocks == blocks[:, :1]).all():
        raise AssertionError("scenario_id not constant within each n_turns-row block")
    if len(set(blocks[:, 0].tolist())) != blocks.shape[0]:
        raise AssertionError("scenario_id repeats across blocks (not scenario-major)")
    return list(event_labels), sids, events_log


def load_pair(rdir: Path, a_name: str, b_name: str, n_rows: int) -> Tuple[np.ndarray, np.ndarray]:
    xA = np.load(rdir / a_name)
    xB = np.load(rdir / b_name)
    if xA.shape != xB.shape or xA.shape[0] != n_rows:
        raise AssertionError(f"{a_name}/{b_name} shapes {xA.shape}/{xB.shape} vs {n_rows} event rows")
    return xA, xB


# ---------------------------------------------------------------------------
# r_eff at an arbitrary threshold, and the A.8 bounds
# ---------------------------------------------------------------------------

class FullPCA:
    """One SVD per (array, config), reused across thresholds. Same arithmetic as
    utils.grounding_estimator.pca_filter, so pca_filter(X, t)[0] == proj[:, :k_at(t)] exactly."""

    def __init__(self, X: np.ndarray):
        X_c = X - X.mean(axis=0)
        U, s, _ = np.linalg.svd(X_c, full_matrices=False)
        self.cumvar = np.cumsum(s**2) / (s**2).sum()
        self.proj = U * s

    def k_at(self, t: float) -> int:
        return max(int(np.searchsorted(self.cumvar, t)) + 1, 2)


def identifiability_at(event_labels: List[str], r_eff: int, eta: float = ETA, alpha: float = ALPHA) -> Dict:
    """check_identifiability_conditions' formulas verbatim, with r_eff supplied by the caller."""
    labels = np.array(event_labels)
    n_agree = int((labels == "agree").sum())
    n_disagree = int((labels == "disagree").sum())
    n_resolve = int((labels == "resolve").sum())
    log_conf = math.log(1 / alpha)
    n_needed_C1 = int(np.ceil((r_eff + log_conf) / eta**2))
    n_needed_C2 = int(np.ceil((r_eff + log_conf) / eta**2))
    n_needed_C3 = int(np.ceil((r_eff // 2 + log_conf) / eta**2))
    return dict(
        n_agree=n_agree, n_disagree=n_disagree, n_resolve=n_resolve, n_total=len(labels),
        r_eff=int(r_eff),
        C1_pass=n_agree >= n_needed_C1, C2_pass=n_disagree >= n_needed_C2, C3_pass=n_resolve >= n_needed_C3,
        n_needed_C1=n_needed_C1, n_needed_C2=n_needed_C2, n_needed_C3=n_needed_C3,
    )


def n_needed_c2_gamma(r_eff: int, gamma: float, eta: float = ETA, alpha: float = ALPHA) -> Optional[int]:
    """App. A.8: n_disagree >~ (r_eff + log(1/alpha)) / (gamma^2 eta^2). None if gamma <= 0 (no n suffices)."""
    if not np.isfinite(gamma) or gamma <= 0:
        return None
    return int(math.ceil((r_eff + math.log(1 / alpha)) / (gamma**2 * eta**2)))


# ---------------------------------------------------------------------------
# E6-gamma
# ---------------------------------------------------------------------------

GAMMA_METHOD_DOC = {
    "gamma_hat (primary, rank_order)": (
        "rho = event_stats['disagree']['canonical_corrs_e'], the canonical correlations of the "
        "disagree rows of the same PCA-projected (k-dim) xA_p, xB_p the estimator uses, sorted "
        "descending. The first r_F ranks (r_F = frame_dim of the same fit) are treated as frame; "
        "the remaining k - r_F ranks (indices r_F .. k-1) as non-frame/divergent. gamma_hat = "
        "min over those ranks of (1 - rho) = 1 - rho[r_F], i.e. one minus the largest "
        "disagreement-conditioned correlation outside the frame block (App. A.8's definition). "
        "Ranks are matched by order only: the disagree-only CCA is a separate fit, so its rank-i "
        "direction need not be the pooled fit's rank-i direction."
    ),
    "gamma_hat_complement (secondary, subspace-matched)": (
        "Whiten each agent's k-dim PCA projection over all rows (Q factor of the centered matrix), "
        "take the pooled CCA directions U (A side) and V (B side) from svd(Qa^T Qb), drop the top "
        "r_F (pooled frame), and run canonical_correlations on the disagree rows of Qa @ U[:, r_F:] "
        "and Qb @ V[:, r_F:]. gamma_hat_complement = 1 - max rho. This conditions on the pooled "
        "frame directions themselves rather than on rank order."
    ),
}


def gamma_estimates(
    pcaA: "FullPCA", pcaB: "FullPCA", event_labels: List[str], metrics: Dict,
) -> Dict:
    k = int(metrics["k"])
    r_F = int(metrics["frame_dim"])
    rho = metrics["event_stats"].get("disagree", {}).get("canonical_corrs_e")
    out: Dict = dict(k=k, r_F=r_F, n_nonframe_ranks=k - r_F)
    if rho is None or k - r_F <= 0:
        out.update(gamma_hat=None, gamma_hat_complement=None, reason="no disagree rows or r_F == k")
        return out
    rho = np.asarray(rho, dtype=float)
    nonframe = rho[r_F:k]
    out["rho_disagree_nonframe_top5"] = nonframe[:5].tolist()
    out["rho_disagree_frame"] = rho[:r_F].tolist()
    out["gamma_hat"] = float(np.min(1.0 - nonframe)) if len(nonframe) else None

    # Secondary: subspace-matched complement of the pooled frame directions.
    xA_p = pcaA.proj[:, :k]  # == pca_filter(xA, threshold)[0][:, :k]
    xB_p = pcaB.proj[:, :k]
    Qa, _ = np.linalg.qr(xA_p - xA_p.mean(0))
    Qb, _ = np.linalg.qr(xB_p - xB_p.mean(0))
    U, s, Vt = np.linalg.svd(Qa.T @ Qb)
    mask = np.asarray(event_labels) == "disagree"
    za = Qa[mask] @ U[:, r_F:]
    zb = Qb[mask] @ Vt.T[:, r_F:]
    rho_c = canonical_correlations(za, zb)
    out["rho_disagree_complement_top5"] = rho_c[:5].tolist()
    out["gamma_hat_complement"] = float(1.0 - rho_c.max()) if len(rho_c) else None
    return out


# ---------------------------------------------------------------------------
# One sweep row
# ---------------------------------------------------------------------------

def compute_row(
    xA: np.ndarray, xB: np.ndarray, event_labels: List[str], scenario_ids: List[str],
    threshold: float, config: str, layer: str, position: str, pcaA: "FullPCA", pcaB: "FullPCA",
    n_perms: int, seed: int, n_boot: int,
) -> Dict:
    t0 = time.time()
    metrics = grounding_metrics_from_activations(
        xA, xB, event_labels, pca_threshold=threshold, null_perms=n_perms, null_seed=seed,
        scenario_ids=scenario_ids, n_boot=n_boot,
    )
    r_eff = pcaA.k_at(threshold)
    ident = identifiability_at(event_labels, r_eff)
    gam = gamma_estimates(pcaA, pcaB, event_labels, metrics)
    n_dis = ident["n_disagree"]
    for name in ("gamma_hat", "gamma_hat_complement"):
        g = gam.get(name)
        nn = n_needed_c2_gamma(r_eff, g) if g is not None else None
        gam[f"n_needed_C2_{name}"] = nn
        gam[f"C2_pass_{name}"] = bool(nn is not None and n_dis >= nn)
    null_std = metrics["null_std"]
    z = (metrics["null_mean"] - metrics["PR"]) / null_std if null_std > 0 else float("nan")
    return dict(
        key=f"{threshold:.2f}|{config}|{layer}|{position}",
        threshold=threshold, config=config, layer=layer, position=position,
        k=int(metrics["k"]),
        frame_dim=int(metrics["frame_dim"]),
        frame_dim_significant=int(metrics["frame_dim_significant"]),
        frame_dim_elbow=int(metrics["frame_dim_elbow"]),
        PR=float(metrics["PR"]),
        null_mean=float(metrics["null_mean"]),
        null_std=float(null_std),
        z=float(z),
        pr_significant=bool(metrics["pr_significant"]),
        PR_ci_lo=float(metrics["PR_ci_lo"]), PR_ci_hi=float(metrics["PR_ci_hi"]),
        canonical_corrs_top10=metrics["canonical_corrs"][:10],
        identifiability=ident,
        gamma=gam,
        event_counts=metrics["event_counts"],
        seconds=round(time.time() - t0, 2),
    )


# ---------------------------------------------------------------------------
# Reference check
# ---------------------------------------------------------------------------

def check_reference(rdir: Path, rows: List[Dict], overrides: Optional[Dict[str, str]] = None) -> Dict:
    report: Dict = dict(passed=True, details={})
    overrides = overrides or {}
    for config, fname in (("pooled", "analysis.json"), ("centered", "analysis_centered.json")):
        path = Path(overrides[config]) if overrides.get(config) else rdir / fname
        row = next((r for r in rows if r["config"] == config and r["layer"] == "last"
                    and abs(r["threshold"] - REFERENCE_THRESHOLD) < 1e-9), None)
        if row is None:
            report["details"][config] = dict(status="no 0.95 final-layer row computed")
            report["passed"] = False
            continue
        if not path.exists():
            report["details"][config] = dict(status=f"{path} missing")
            report["passed"] = False
            continue
        with open(path) as f:
            stored = json.load(f)
        m = stored["metrics"]
        mism = {}
        for key in REFERENCE_KEYS_FLOAT:
            if not np.isclose(row[key], m[key], rtol=1e-6, atol=1e-9):
                mism[key] = dict(ours=row[key], stored=m[key])
        for key in REFERENCE_KEYS_INT:
            if int(row[key]) != int(m[key]):
                mism[key] = dict(ours=row[key], stored=m[key])
        z_stored = (m["null_mean"] - m["PR"]) / m["null_std"]
        if not np.isclose(row["z"], z_stored, rtol=1e-6, atol=1e-9):
            mism["z"] = dict(ours=row["z"], stored=z_stored)
        sid = stored.get("identifiability", {})
        for key in ("r_eff", "C1_pass", "C2_pass", "C3_pass", "n_needed_C1", "n_needed_C2", "n_needed_C3"):
            if key in sid and sid[key] != row["identifiability"][key]:
                mism[f"identifiability.{key}"] = dict(ours=row["identifiability"][key], stored=sid[key])
        report["details"][config] = dict(status="match" if not mism else "MISMATCH", mismatches=mism,
                                         reference=str(path),
                                         z_stored=z_stored, z_ours=row["z"])
        if mism:
            report["passed"] = False
    return report


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def layer_pairs(rdir: Path) -> List[Tuple[str, str, str, str]]:
    """(xA file, xB file, layer, position) for every archived per-layer pair."""
    out = []
    for p in sorted(rdir.glob("xA_*_L*.npy")):
        m = LAYER_FILE_RE.match(p.name)
        if not m:
            continue
        b = rdir / p.name.replace("xA_", "xB_", 1)
        if b.exists():
            out.append((p.name, b.name, f"L{int(m.group(2))}", m.group(1)))
    out.sort(key=lambda t: (t[3], int(t[2][1:])))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", required=True, help="one archived run directory (read-only)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_perms", type=int, default=500)
    ap.add_argument("--n_boot", type=int, default=20, help="bootstrap draws (CIs only; not in this table)")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.90, 0.95, 0.99])
    ap.add_argument("--configs", nargs="+", default=["pooled", "centered"], choices=["pooled", "centered"])
    ap.add_argument("--layers_sweep", action="store_true",
                    help="also run centered @0.95 on every x{A,B}_{answer,context_end}_L*.npy pair (E8)")
    ap.add_argument("--skip_final", action="store_true", help="skip the final-layer E1 rows (layers only)")
    ap.add_argument("--check_reference", action="store_true",
                    help="assert 0.95 final-layer rows reproduce analysis.json / analysis_centered.json")
    ap.add_argument("--reference_pooled", default=None,
                    help="stored pooled analysis JSON for --check_reference (default <results_dir>/analysis.json)")
    ap.add_argument("--reference_centered", default=None,
                    help="stored centered analysis JSON (default <results_dir>/analysis_centered.json; "
                         "Qwen2.5-72B's lives in $SCRATCH)")
    args = ap.parse_args()

    if args.check_reference and (args.seed != 0 or args.n_perms != 500):
        ap.error("--check_reference needs --seed 0 --n_perms 500 (the stored analyses' settings)")
    if args.check_reference and (REFERENCE_THRESHOLD not in args.thresholds or args.skip_final):
        ap.error("--check_reference needs the 0.95 final-layer rows")

    t_start = time.time()
    rdir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    if out_dir.resolve() == rdir.resolve():
        ap.error("--out_dir must not be the run directory")
    out_dir.mkdir(parents=True, exist_ok=True)

    event_labels, sids, _ = load_run_metadata(rdir)
    n_rows = len(event_labels)
    rows: List[Dict] = []
    ref_ident: Dict[str, Dict] = {}

    def run_block(a_name: str, b_name: str, layer: str, position: str,
                  thresholds: List[float], configs: List[str]) -> None:
        xA_raw, xB_raw = load_pair(rdir, a_name, b_name, n_rows)
        for config in configs:
            if config == "centered":
                xA, xB = center_by_scenario(xA_raw, sids), center_by_scenario(xB_raw, sids)
            else:
                xA, xB = xA_raw, xB_raw
            pcaA, pcaB = FullPCA(xA), FullPCA(xB)
            for thr in thresholds:
                print(f"[{layer}/{position}] {config} @ {thr:.2f}: r_eff={pcaA.k_at(thr)} ...", flush=True)
                row = compute_row(xA, xB, event_labels, sids, thr, config, layer, position,
                                  pcaA, pcaB, args.n_perms, args.seed, args.n_boot)
                if layer == "last" and abs(thr - REFERENCE_THRESHOLD) < 1e-9:
                    # The re-implemented bound must equal the existing function at 0.95.
                    ref = check_identifiability_conditions(event_labels, xA, xB)
                    ref = {kk: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for kk, v in ref.items()}
                    if ref != row["identifiability"]:
                        raise AssertionError(f"identifiability_at != check_identifiability_conditions: "
                                             f"{row['identifiability']} vs {ref}")
                    ref_ident[config] = ref
                print(f"    k={row['k']} r_F={row['frame_dim']} (sig {row['frame_dim_significant']}, "
                      f"elbow {row['frame_dim_elbow']}) PR={row['PR']:.4f} null={row['null_mean']:.4f}"
                      f"+-{row['null_std']:.4f} z={row['z']:.3f} "
                      f"C={int(row['identifiability']['C1_pass'])}{int(row['identifiability']['C2_pass'])}"
                      f"{int(row['identifiability']['C3_pass'])} gamma={row['gamma'].get('gamma_hat')} "
                      f"[{row['seconds']}s]", flush=True)
                rows.append(row)
            del pcaA, pcaB
        del xA_raw, xB_raw

    if not args.skip_final:
        run_block("xA_last.npy", "xB_last.npy", "last", "last", args.thresholds, args.configs)
    if args.layers_sweep:
        for a_name, b_name, layer, position in layer_pairs(rdir):
            run_block(a_name, b_name, layer, position, [REFERENCE_THRESHOLD], ["centered"])

    # E6-gamma summary: the centered, final-layer, 0.95 fit.
    e6 = None
    c95 = next((r for r in rows if r["config"] == "centered" and r["layer"] == "last"
                and abs(r["threshold"] - REFERENCE_THRESHOLD) < 1e-9), None)
    if c95 is not None:
        g = c95["gamma"]
        e6 = dict(
            row_key=c95["key"], eta=ETA, alpha=ALPHA, r_eff=c95["identifiability"]["r_eff"],
            n_disagree=c95["identifiability"]["n_disagree"],
            n_needed_C2_gamma1=c95["identifiability"]["n_needed_C2"],
            C2_pass_gamma1=c95["identifiability"]["C2_pass"],
            gamma_hat=g.get("gamma_hat"), n_needed_C2=g.get("n_needed_C2_gamma_hat"),
            C2_pass=g.get("C2_pass_gamma_hat"),
            gamma_hat_complement=g.get("gamma_hat_complement"),
            n_needed_C2_complement=g.get("n_needed_C2_gamma_hat_complement"),
            C2_pass_complement=g.get("C2_pass_gamma_hat_complement"),
            method=GAMMA_METHOD_DOC,
            formula="n_needed_C2 = ceil((r_eff + log(1/alpha)) / (gamma_hat^2 * eta^2)); "
                    "r_eff = pca_filter(xA_centered, 0.95) k, as check_identifiability_conditions",
        )

    ref_report = check_reference(
        rdir, rows, {"pooled": args.reference_pooled, "centered": args.reference_centered},
    ) if args.check_reference else None

    result = dict(
        meta=dict(
            git_sha=git_sha(), args=vars(args), results_dir=str(rdir.resolve()),
            wall_clock_s=round(time.time() - t_start, 1), n_rows=n_rows,
            d=int(np.load(rdir / "xA_last.npy", mmap_mode="r").shape[1]),
            k={r["key"]: r["k"] for r in rows},
            eta=ETA, alpha=ALPHA,
            z_definition="(null_mean - PR) / null_std; row-shuffle null as in grounding_metrics_from_activations",
            r_eff_definition="pca_filter(xA, threshold) k (xA side only, as check_identifiability_conditions)",
            row_key="threshold|config|layer|position; layer/position 'last' = xA_last/xB_last",
        ),
        rows=rows,
        rows_by_key={r["key"]: r for r in rows},
        e6_gamma=e6,
        reference_check=ref_report,
    )
    out_path = out_dir / "sweeps.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"Wrote {out_path} ({len(rows)} rows, {result['meta']['wall_clock_s']}s)")

    if ref_report is not None:
        print(f"Reference check: {'PASS' if ref_report['passed'] else 'FAIL'}")
        for cfg, det in ref_report["details"].items():
            print(f"  {cfg}: {det.get('status')} {det.get('mismatches', '')}")
        if not ref_report["passed"]:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
