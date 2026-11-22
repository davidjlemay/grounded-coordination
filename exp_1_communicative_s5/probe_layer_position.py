"""
Layer/position probing-classifier diagnostic.

Motivation (notes/v2_mirror_task_h1_h2_diagnosis.md, "Reframing" section, 2026-09-02): role A's
emitted True/False answer was found to be content-insensitive -- constant across every turn and
scenario on some models -- which breaks every branch-derived analysis downstream (H2,
invariant_core, frame_coordination), since the branch label is just a re-encoding of the
scripted ground-truth condition once the model's own prediction never varies. This script checks
a different, independent question: does the model's INTERNAL representation encode the
disambiguating content, at some layer or position, even though the FINAL answer-token read-out
doesn't reflect it?

For each captured (agent, position, layer) activation array, fits a cross-validated logistic
regression predicting the per-turn scripted ground truth (gt_at_turn -- NOT the terminal
gt_A_knows/gt_B_knows field, which is constant per scenario and the wrong target; see
run_experiment.py's per-turn ground-truth logging) directly from the saved hidden states,
bypassing the model's own (possibly broken) True/False prediction entirely. Held-out AUC is
compared against a scenario-block-permutation null.

Three additional controls (notes/gt_b_target_fix_assessment.md §3), all CPU-only on the same
saved activations:

1. **Turn-stratified AUC.** The pooled fit above mixes turns 0-1 (constant truth, trivial),
   turn 3 (the scripted resolution is stated outright, surface-readable) and turn 2 (the only
   turn requiring genuine tracking -- every model's behavioral accuracy sits at or below base
   rate there). `--turn_stratify` (default on) also fits + null-tests each turn separately, so
   a reader can see whether decoding survives at turn 2 alone rather than being carried by the
   easy turns.
2. **Control-task selectivity** (Hewitt & Liang, 2019). The permutation null re-uses other
   scenarios' real label sequences, which could still carry whatever surface correlate the real
   label has. The control task instead assigns each scenario a FIXED, content-independent label
   (one Bernoulli draw at the target's overall base rate, held constant across that scenario's
   turns) and fits the identical probe on it once (not resampled -- a control task measures the
   probe's own capacity to fit an arbitrary same-base-rate label, not a null distribution).
   `selectivity = observed_auc - control_task_auc` is the number a reviewer citing Hewitt &
   Liang will expect.
3. **Multiple-comparisons reporting.** Each combo's permutation draws now also yield an
   empirical p-value; `main()` applies Benjamini-Hochberg FDR correction across all combos
   probed for a model and reports the corrected count alongside the uncorrected one.

Usage:
    python -m exp_1_communicative_s5.probe_layer_position --results_dir outputs/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from utils.event_logger import load_events


def _streaming_pca_filter(
    path: Path, var_threshold: float = 0.95, batch_size: int = 1000, max_components: int = 200,
) -> Tuple[np.ndarray, int]:
    """Memory-bounded counterpart to utils.grounding_estimator.pca_filter (that one does a
    single full in-memory SVD -- fine for the main pipeline's one-array-at-a-time usage, too
    much once several (agent, position, layer) arrays are held at once across parallel workers,
    and d_model varies run to run with model size).

    Loads via mmap (np.load(..., mmap_mode='r')) so the raw array is never fully materialized,
    and fits/transforms via sklearn's IncrementalPCA in `batch_size`-row chunks -- peak memory
    is O(batch_size x d_model), not O(n x d_model), independent of how many total rows/scenarios
    or how large the probed model's hidden size is.

    max_components bounds IncrementalPCA's own cost (must be <= batch_size) and is a real
    approximation if the true 95%-variance rank exceeds it -- prints a warning in that case
    rather than silently under-selecting. In practice real transformer hidden states have been
    observed at k~10 (see notes/v2_mirror_task_h1_h2_diagnosis.md), so 200 is generous headroom,
    not a tight cap.
    """
    from sklearn.decomposition import IncrementalPCA

    X = np.load(path, mmap_mode="r")
    n, d = X.shape
    n_components = max(2, min(max_components, batch_size, n, d))
    ipca = IncrementalPCA(n_components=n_components, batch_size=batch_size)
    for start in range(0, n, batch_size):
        ipca.partial_fit(np.asarray(X[start:start + batch_size]))

    cumvar = np.cumsum(ipca.explained_variance_ratio_)
    if cumvar[-1] < var_threshold:
        print(f"  [warn] {path.name}: max_components={n_components} only explains "
              f"{cumvar[-1]:.3f} variance (< {var_threshold} target) -- increase "
              f"--pca_max_components if this array's effective rank is actually higher.")
    k = max(min(int(np.searchsorted(cumvar, var_threshold)) + 1, n_components), 2)

    chunks = [ipca.transform(np.asarray(X[start:start + batch_size]))[:, :k]
              for start in range(0, n, batch_size)]
    return np.concatenate(chunks, axis=0), k


# ---------------------------------------------------------------------------
# Activation array enumeration
# ---------------------------------------------------------------------------

def _enumerate_activation_arrays(results_dir: Path, results: Dict) -> List[Tuple[str, str, int, Path]]:
    """(agent, position, layer, path) for every activation array run_experiment.py saved --
    the special xA_last.npy/xB_last.npy ("answer" at the true final layer, per results['last_layer'])
    plus everything recorded in results['activation_files']."""
    out = []
    last_layer = results.get("last_layer")
    if last_layer is not None:
        out.append(("A", "answer", last_layer, results_dir / "xA_last.npy"))
        out.append(("B", "answer", last_layer, results_dir / "xB_last.npy"))
    for key, files in results.get("activation_files", {}).items():
        position, _, layer_str = key.rpartition("_L")
        layer = int(layer_str)
        out.append(("A", position, layer, results_dir / files["A"]))
        out.append(("B", position, layer, results_dir / files["B"]))
    return out


# ---------------------------------------------------------------------------
# Probe fitting
# ---------------------------------------------------------------------------

def _fit_probe_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5) -> float:
    """Cross-validated held-out AUC for X -> y, grouped by scenario_id so a scenario's own
    (correlated) turns never split across train/test -- the same group-integrity requirement
    the rest of this codebase applies via episode-level bootstrap resampling elsewhere
    (e.g. utils.grounding_estimator.bootstrap_canonical_corrs)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score

    n_splits = min(n_splits, len(np.unique(groups)))
    if n_splits < 2:
        return float("nan")
    gkf = GroupKFold(n_splits=n_splits)
    aucs = []
    for train_idx, test_idx in gkf.split(X, y, groups):
        y_train, y_test = y[train_idx], y[test_idx]
        if len(set(y_train.tolist())) < 2 or len(set(y_test.tolist())) < 2:
            continue  # degenerate fold (all one class) -- AUC undefined, skip
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(X[train_idx], y_train)
        proba = clf.predict_proba(X[test_idx])[:, 1]
        aucs.append(roc_auc_score(y_test, proba))
    return float(np.mean(aucs)) if aucs else float("nan")


def _scenario_block_permute(y: np.ndarray, scenario_ids: np.ndarray, turn_idx: np.ndarray, rng) -> np.ndarray:
    """Null construction: reassign each scenario's OWN label sequence (ordered by turn) to a
    DIFFERENT, randomly chosen scenario's activation rows, matched turn-for-turn. Row-independent
    label shuffling would be too easy a null here -- gt_at_turn is scenario+turn-determined, not
    i.i.d. per row, so it must be permuted as whole per-scenario sequences (same principle as the
    codebase's existing scenario-level bootstrap resampling), not row-by-row.
    """
    unique_ids = np.unique(scenario_ids)
    perm_map = dict(zip(unique_ids, rng.permutation(unique_ids)))
    rows_by_scenario = {
        sid: np.where(scenario_ids == sid)[0][np.argsort(turn_idx[scenario_ids == sid])]
        for sid in unique_ids
    }
    y_perm = np.empty_like(y)
    for sid in unique_ids:
        src_rows = rows_by_scenario[perm_map[sid]]
        dst_rows = rows_by_scenario[sid]
        n = min(len(src_rows), len(dst_rows))
        y_perm[dst_rows[:n]] = y[src_rows[:n]]
    return y_perm


def _make_control_task_labels(y: np.ndarray, scenario_ids: np.ndarray, rng) -> np.ndarray:
    """Hewitt & Liang (2019) control task: each scenario gets a FIXED label, independent of its
    actual content, drawn once at the target's overall base rate and held constant across that
    scenario's turns -- unlike _scenario_block_permute (which reassigns another scenario's real
    per-turn sequence, and so could still carry whatever surface correlate the real label has),
    this label has no content to correlate with by construction. One draw, not resampled: a
    control task measures probe capacity/selectivity, not a null distribution."""
    unique_ids = np.unique(scenario_ids)
    p = float(np.mean(y))
    draws = rng.random(len(unique_ids)) < p
    control_by_scenario = dict(zip(unique_ids, draws.astype(int)))
    return np.array([control_by_scenario[sid] for sid in scenario_ids])


def _fit_probe_cv_subset(X: np.ndarray, y: np.ndarray, scenario_ids: np.ndarray, turn_idx: np.ndarray,
                          mask: np.ndarray, n_perms: int, n_splits: int, rng) -> Dict:
    """Same fit + scenario-block-permutation-null logic as the pooled path in probe_one, applied
    to a row subset (e.g. one turn). Each scenario contributes at most one row within a single
    turn, so a plain per-row permutation of y within the subset already IS the turn-restricted
    special case of _scenario_block_permute (no turn-matching needed -- there's only one turn
    present)."""
    y_s, sids_s = y[mask], scenario_ids[mask]
    if len(set(y_s.tolist())) < 2:
        return dict(observed_auc=float("nan"), null_mean=float("nan"), null_std=float("nan"),
                     significant=False, n_samples=int(mask.sum()),
                     reason="single class in this subset -- no variation to decode")
    X_s = X[mask]
    observed_auc = _fit_probe_cv(X_s, y_s, sids_s, n_splits=n_splits)
    null_aucs = []
    for _ in range(n_perms):
        y_null = rng.permutation(y_s)
        if len(set(y_null.tolist())) < 2:
            continue
        null_aucs.append(_fit_probe_cv(X_s, y_null, sids_s, n_splits=n_splits))
    null_aucs = [a for a in null_aucs if not np.isnan(a)]
    null_mean = float(np.mean(null_aucs)) if null_aucs else float("nan")
    null_std = float(np.std(null_aucs)) if null_aucs else float("nan")
    significant = bool(not np.isnan(observed_auc) and not np.isnan(null_mean)
                        and observed_auc > null_mean + 2 * null_std)
    return dict(observed_auc=observed_auc, null_mean=null_mean, null_std=null_std,
                 significant=significant, n_samples=int(mask.sum()))


def probe_one(
    path: Path,
    y: np.ndarray,
    scenario_ids: np.ndarray,
    turn_idx: np.ndarray,
    pca_threshold: float = 0.95,
    pca_batch_size: int = 1000,
    pca_max_components: int = 200,
    n_splits: int = 5,
    n_perms: int = 200,
    seed: int = 0,
    turn_stratify: bool = True,
) -> Dict:
    """Fit + null-test one (agent, position, layer) activation array against its ground-truth
    target. Returns observed/null AUC and significance. Takes a path, not a pre-loaded array,
    so the memory-bounded load (see _streaming_pca_filter) happens inside this call -- matters
    when several of these run as separate parallel processes (see _process_combo), each of
    which would otherwise hold its own fully-materialized copy of a potentially large array."""
    if len(set(y.tolist())) < 2:
        return dict(
            observed_auc=float("nan"), null_mean=float("nan"), null_std=float("nan"),
            significant=False, k_pca=0, n_samples=len(y),
            reason="target has a single class -- no variation to decode",
        )

    X_p, k = _streaming_pca_filter(path, pca_threshold, pca_batch_size, pca_max_components)
    observed_auc = _fit_probe_cv(X_p, y, scenario_ids, n_splits=n_splits)

    rng = np.random.default_rng(seed)
    null_aucs = []
    for _ in range(n_perms):
        y_null = _scenario_block_permute(y, scenario_ids, turn_idx, rng)
        if len(set(y_null.tolist())) < 2:
            continue
        null_aucs.append(_fit_probe_cv(X_p, y_null, scenario_ids, n_splits=n_splits))
    null_aucs = [a for a in null_aucs if not np.isnan(a)]
    null_mean = float(np.mean(null_aucs)) if null_aucs else float("nan")
    null_std = float(np.std(null_aucs)) if null_aucs else float("nan")

    significant = bool(
        not np.isnan(observed_auc) and not np.isnan(null_mean)
        and observed_auc > null_mean + 2 * null_std
    )
    # Empirical permutation p-value (one-sided: fraction of null draws >= observed), for
    # multiple-comparisons correction across combos in main() -- the +1/+1 is the standard
    # finite-permutation correction so p is never reported as exactly 0.
    if null_aucs and not np.isnan(observed_auc):
        p_value = (1 + sum(1 for a in null_aucs if a >= observed_auc)) / (1 + len(null_aucs))
    else:
        p_value = float("nan")

    # Control-task selectivity (Hewitt & Liang) -- one fixed draw, a different rng stream than
    # the null's so it isn't just another null sample.
    control_rng = np.random.default_rng(seed + 1_000_003)
    y_control = _make_control_task_labels(y, scenario_ids, control_rng)
    if len(set(y_control.tolist())) >= 2:
        control_task_auc = _fit_probe_cv(X_p, y_control, scenario_ids, n_splits=n_splits)
    else:
        control_task_auc = float("nan")
    selectivity = (observed_auc - control_task_auc
                   if not (np.isnan(observed_auc) or np.isnan(control_task_auc)) else float("nan"))

    per_turn: Dict[str, Dict] = {}
    if turn_stratify:
        turn_rng = np.random.default_rng(seed + 2_000_003)
        for t in sorted(set(turn_idx.tolist())):
            per_turn[str(t)] = _fit_probe_cv_subset(
                X_p, y, scenario_ids, turn_idx, turn_idx == t, n_perms, n_splits, turn_rng,
            )

    return dict(
        observed_auc=observed_auc, null_mean=null_mean, null_std=null_std,
        significant=significant, p_value=p_value, k_pca=k, n_samples=len(y),
        control_task_auc=control_task_auc, selectivity=selectivity,
        per_turn=per_turn,
    )


# ---------------------------------------------------------------------------
# Parallel worker (one per (agent, position, layer) combo)
# ---------------------------------------------------------------------------

def _process_combo(
    agent: str, position: str, layer: int, path: Path,
    y: np.ndarray, scenario_ids: np.ndarray, turn_idx: np.ndarray, n_events: int,
    pca_threshold: float, pca_batch_size: int, pca_max_components: int,
    n_splits: int, n_perms: int, seed: int, turn_stratify: bool,
) -> Tuple[str, Dict]:
    """Runs in its own process under joblib's loky backend (see main()'s Parallel call).
    Pins this process's BLAS thread count to 1 BEFORE numpy/sklearn are touched: each worker's
    numpy/sklearn calls would otherwise try to multi-thread via BLAS on top of joblib's own
    process-level parallelism, oversubscribing the job's CPU allocation (n_jobs processes x
    BLAS-default-threads each, e.g. 8 workers x 8 BLAS threads = 64 threads on an 8-core
    allocation) rather than actually using the 8 cores as 8-way parallelism.
    """
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"

    key = f"{agent}_{position}_L{layer}"
    if not path.exists():
        return key, dict(reason=f"{path.name} not found")
    n_rows = int(np.load(path, mmap_mode="r").shape[0])
    if n_rows != n_events:
        return key, dict(reason=f"{path.name}: {n_rows} rows != {n_events} events.jsonl rows")

    res = probe_one(
        path, y, scenario_ids, turn_idx,
        pca_threshold=pca_threshold, pca_batch_size=pca_batch_size, pca_max_components=pca_max_components,
        n_splits=n_splits, n_perms=n_perms, seed=seed, turn_stratify=turn_stratify,
    )
    return key, res


def _bh_fdr(p_values: List[float], alpha: float = 0.05) -> Tuple[List[bool], List[float]]:
    """Benjamini-Hochberg FDR correction across a family of p-values. Returns (significant,
    q_values) in the SAME order as the input. Standard step-up procedure: sort ascending, find
    the largest i with p_(i) <= (i/n) * alpha, reject all p_(1..i); q-values are the usual
    running-minimum-from-the-top adjusted p-values."""
    n = len(p_values)
    if n == 0:
        return [], []
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    thresh = alpha * (np.arange(1, n + 1) / n)
    below = ranked <= thresh
    cutoff = ranked[np.where(below)[0].max()] if below.any() else -1.0
    sig = p <= cutoff
    q_ranked = np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0, 1)
    q = np.empty(n)
    q[order] = q_ranked
    return sig.tolist(), q.tolist()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", required=True, type=Path)
    ap.add_argument("--n_splits", type=int, default=5, help="Group-K-fold CV splits (grouped by scenario_id).")
    ap.add_argument("--n_perms", type=int, default=200, help="Scenario-block permutations for the null.")
    ap.add_argument("--pca_threshold", type=float, default=0.95)
    ap.add_argument("--pca_batch_size", type=int, default=1000,
                     help="IncrementalPCA batch size -- bounds peak memory per worker to "
                          "roughly batch_size x d_model, independent of total row count. "
                          "Lower this for bigger models (larger d_model) if memory is tight.")
    ap.add_argument("--pca_max_components", type=int, default=200,
                     help="Cap on IncrementalPCA's n_components (must be <= pca_batch_size). "
                          "Real transformer hidden states have needed ~10 in practice; this is "
                          "headroom, not a tight fit -- a '[warn]' print flags if it's too low.")
    ap.add_argument("--n_jobs", type=int, default=None,
                     help="Parallel worker processes across (agent, position, layer) combos "
                          "(joblib, loky backend). Default: min(n_combos, os.cpu_count()). Each "
                          "worker holds one activation array's PCA batch at a time (see "
                          "--pca_batch_size), so peak memory scales with n_jobs x batch_size x "
                          "d_model -- reduce n_jobs and/or --pca_batch_size together for larger "
                          "models if you hit the job's --mem limit.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--turn_stratify", dest="turn_stratify", action="store_true", default=True,
                     help="Also fit + null-test each turn separately (default on) -- the pooled "
                          "AUC mixes trivial/surface-readable turns with turn 2, the only one "
                          "requiring genuine tracking. See module docstring.")
    ap.add_argument("--no_turn_stratify", dest="turn_stratify", action="store_false",
                     help="Skip per-turn fitting (faster; pooled AUC only).")
    ap.add_argument("--fdr_alpha", type=float, default=0.05,
                     help="Benjamini-Hochberg FDR level applied across all combos probed for "
                          "this model (not per-combo -- see main()'s summary print).")
    args = ap.parse_args()

    rdir = args.results_dir
    with open(rdir / "results.json") as f:
        results = json.load(f)

    events = load_events(str(rdir / "events.jsonl"))
    if not events or "gt_A_at_turn" not in events[0]:
        raise ValueError(
            "events.jsonl has no 'gt_A_at_turn'/'gt_B_at_turn' fields -- this results_dir "
            "predates the per-turn ground-truth logging added for this diagnostic (see "
            "notes/v2_mirror_task_h1_h2_diagnosis.md). Re-run run_experiment.py first."
        )
    scenario_ids = np.array([e["scenario_id"] for e in events])
    turn_idx = np.array([e["turn_idx"] for e in events])
    gt_A_at_turn = np.array([bool(e["gt_A_at_turn"]) for e in events], dtype=int)
    gt_B_at_turn = np.array([bool(e["gt_B_at_turn"]) for e in events], dtype=int)
    # Both agents are asked the identical fixed query naming B (the Follower), so both agents'
    # activations are probed against the same target, gt_B_at_turn -- matches the
    # run_experiment.py grading fix; see notes/qwen2.5_32b_second_cluster_replication.md §4.
    # (The crossed pairing this replaced, {"A": gt_B, "B": gt_A}, only holds for
    # dialogue_generator.py's own {other}-templated query, unused by any current dataset; under
    # it every agent-B combo's target was a single class, returning nan before activations
    # even loaded.)
    target_for_agent = {"A": gt_B_at_turn, "B": gt_B_at_turn}

    arrays = _enumerate_activation_arrays(rdir, results)
    n_jobs = args.n_jobs or min(len(arrays), os.cpu_count() or 1)
    print(f"Probing {len(arrays)} (agent, position, layer) activation arrays across {n_jobs} "
          f"parallel workers ({args.n_splits}-fold group CV, {args.n_perms}-permutation null, "
          f"streaming PCA batch_size={args.pca_batch_size})...")

    from joblib import Parallel, delayed

    jobs = [
        delayed(_process_combo)(
            agent, position, layer, path,
            target_for_agent[agent], scenario_ids, turn_idx, len(events),
            args.pca_threshold, args.pca_batch_size, args.pca_max_components,
            args.n_splits, args.n_perms, args.seed, args.turn_stratify,
        )
        for agent, position, layer, path in arrays
    ]
    completed = Parallel(n_jobs=n_jobs, backend="loky")(jobs)

    all_results: Dict[str, Dict] = {}
    for key, res in completed:
        all_results[key] = res
        if "reason" in res and "observed_auc" not in res:
            print(f"  [skip] {key}: {res['reason']}")
            continue
        sig = "***" if res.get("significant") else "   "
        auc = res.get("observed_auc", float("nan"))
        nm = res.get("null_mean", float("nan"))
        sel = res.get("selectivity", float("nan"))
        turn2 = res.get("per_turn", {}).get("2", {})
        turn2_auc = turn2.get("observed_auc", float("nan"))
        turn2_sig = "***" if turn2.get("significant") else "   "
        print(f"  {sig} {key:20s} AUC={auc:.3f}  null={nm:.3f}  selectivity={sel:.3f}  "
              f"k_pca={res.get('k_pca', 0)}  | turn2 {turn2_sig} AUC={turn2_auc:.3f}"
              + (f"  ({res['reason']})" if "reason" in res else ""))

    # Benjamini-Hochberg FDR across every combo probed for this model (not per-combo) -- 8-16
    # combos each carrying their own uncorrected 2-sigma significance call, per model, is exactly
    # the kind of uncorrected multiple-comparisons family a reviewer will ask about.
    keys_with_p = [k for k, v in all_results.items() if not np.isnan(v.get("p_value", float("nan")))]
    if keys_with_p:
        p_values = [all_results[k]["p_value"] for k in keys_with_p]
        sig_fdr, q_values = _bh_fdr(p_values, alpha=args.fdr_alpha)
        for k, s, q in zip(keys_with_p, sig_fdr, q_values):
            all_results[k]["significant_fdr"] = s
            all_results[k]["q_value"] = q

    out_path = rdir / "layer_position_probe.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {out_path}")

    significant = [k for k, v in all_results.items() if v.get("significant")]
    n_tested = len(keys_with_p)
    n_fdr = sum(1 for k in keys_with_p if all_results[k].get("significant_fdr"))
    n_turn2 = sum(1 for k in all_results if all_results[k].get("per_turn", {}).get("2", {}).get("significant"))
    sel_vals = [v["selectivity"] for v in all_results.values() if not np.isnan(v.get("selectivity", float("nan")))]
    print(f"\n{len(significant)}/{len(all_results)} combos significant (uncorrected, 2-sigma); "
          f"{n_fdr}/{n_tested} after Benjamini-Hochberg FDR (q<{args.fdr_alpha}); "
          f"{n_turn2}/{len(all_results)} significant at turn 2 alone.")
    if sel_vals:
        print(f"Control-task selectivity (Hewitt & Liang): mean {np.mean(sel_vals):.3f}, "
              f"min {np.min(sel_vals):.3f} -- observed AUC minus a probe fit on the same "
              f"pipeline with a fixed, content-independent per-scenario label.")

    if significant:
        print(f"\nSignificant above-chance decoding at: {significant}")
        print("-> the model's internal state encodes the disambiguating content at these "
              "(agent, position, layer) combinations, even where the final answer-token "
              "read-out doesn't reflect it.")
    else:
        print("\nNo (agent, position, layer) combination decoded above the permutation null.")
        print("-> no evidence the representation is there at this model scale; consistent "
              "with a genuine model-scale limitation rather than a mis-elicited read-out.")


if __name__ == "__main__":
    main()
