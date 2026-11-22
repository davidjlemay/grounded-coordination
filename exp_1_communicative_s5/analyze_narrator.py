"""
WP-F (narrator baseline, G1): centered H1 pipeline on three role pairs.

  (D, F)  Director vs Follower   -- xA/xB from an archived run_experiment.py run (--results_dir)
  (D, N)  Director vs Narrator   -- xA from the run, xN from run_narrator.py (--narrator_dir)
  (F, N)  Follower vs Narrator   -- xB from the run, xN from run_narrator.py

Each pair goes through exactly what `evaluate.py --center_by_scenario` does for H1: per-episode
centering (center_by_scenario), then grounding_metrics_from_activations (PCA 0.95, Procrustes,
PR, row-shuffle null, r_F = min(significant, elbow)). On top of that it adds the turn-matched null
from WP-A's shared interface (episodes re-paired within turn). z = (null_mean - PR) / null_std.

Pre-registered reading (plan, WP-F): if D-F z clearly exceeds D-N and F-N, there is role-specific
shared structure beyond common text; if they are equal, the frame is "same model, same text".

Usage (from AgentAlignment/):
    python -m exp_1_communicative_s5.analyze_narrator \\
        --results_dir <run_experiment output dir> --narrator_dir <run_narrator output dir> \\
        --out_dir <writable dir> [--seed 0 --n_perms 500 --act last]

Writes <out_dir>/narrator_analysis.json. Never writes into --results_dir or --narrator_dir.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from gen import procrustes  # noqa: E402  (same function grounding_estimator re-exports)
from utils.event_logger import load_events  # noqa: E402
from utils.grounding_estimator import (  # noqa: E402
    center_by_scenario,
    grounding_metrics_from_activations,
    participation_ratio,
    pca_filter,
)
from utils.subspace_id import detect_event_exogenous  # noqa: E402


# ===========================================================================
# _compat: local copy of WP-A's shared interface (utils/null_controls.py).
# Identical signatures to the plan. DELETE THIS BLOCK AT MERGE and replace with
#     from utils.null_controls import episode_permutation, pr_null
# ===========================================================================

def _derangement(m: int, rng: np.random.Generator, max_tries: int = 1000) -> np.ndarray:
    """Uniform random permutation of range(m) with no fixed points (m >= 2), by rejection."""
    for _ in range(max_tries):
        p = rng.permutation(m)
        if not np.any(p == np.arange(m)):
            return p
    order = rng.permutation(m)  # fallback (practically unreachable): a random m-cycle
    p = np.empty(m, dtype=int)
    p[order] = np.roll(order, -1)
    return p


def episode_permutation(scenario_ids: np.ndarray, turn_idx: np.ndarray, rng: np.random.Generator,
                        strata: Optional[np.ndarray] = None,      # per-row cell label; partner drawn within cell
                        require_differ: Optional[np.ndarray] = None,  # per-row label partner must differ on
                        ) -> Tuple[np.ndarray, int]:
    """Row index array that re-pairs whole episodes, keeping each row's turn fixed.
    Returns (perm, n_unpaired).

    Row r (episode i, turn t) maps to the row of (episode j, turn t), with j != i drawn within
    i's stratum (if given). Without require_differ, j = sigma(i) for a uniform derangement sigma
    of the stratum's episodes, so each partner episode is used exactly once. With require_differ,
    j is drawn uniformly (with replacement) from the stratum's episodes whose label differs.
    An episode with no eligible partner keeps its own rows and counts toward n_unpaired
    (episodes, not rows). A partner lacking turn t leaves that row unpermuted.
    """
    sids = np.asarray(scenario_ids)
    turns = np.asarray(turn_idx).astype(int)
    n = len(sids)
    eps, first, ep_of_row = np.unique(sids, return_index=True, return_inverse=True)
    n_ep = len(eps)
    T = int(turns.max()) + 1
    row_of = -np.ones((n_ep, T), dtype=int)
    row_of[ep_of_row, turns] = np.arange(n)

    def per_episode(labels):
        lab = np.asarray(labels)
        ep_lab = lab[first]
        if not np.all(lab == ep_lab[ep_of_row]):
            raise ValueError("label must be constant within each episode")
        return ep_lab

    ep_stratum = per_episode(strata) if strata is not None else np.zeros(n_ep, dtype=int)
    ep_label = per_episode(require_differ) if require_differ is not None else None

    partner = np.arange(n_ep)
    n_unpaired = 0
    for s in np.unique(ep_stratum):
        members = np.flatnonzero(ep_stratum == s)
        if ep_label is None:
            if len(members) < 2:
                n_unpaired += len(members)
                continue
            partner[members] = members[_derangement(len(members), rng)]
        else:
            for i in members:
                eligible = members[ep_label[members] != ep_label[i]]
                if len(eligible) == 0:
                    n_unpaired += 1
                else:
                    partner[i] = eligible[rng.integers(len(eligible))]

    perm = row_of[partner[ep_of_row], turns]
    missing = perm < 0
    perm[missing] = np.arange(n)[missing]
    return perm, int(n_unpaired)


def pr_null(xA_p: np.ndarray, xB_p: np.ndarray, perm_fn, n_perms: int, seed: int) -> Tuple[float, float]:
    """PR null mean/std; perm_fn(rng) -> perm. With perm_fn = row shuffle it must equal
    grounding_estimator.random_rotation_null exactly for the same seed.

    Same loop as random_rotation_null: perm is applied to xA_p's rows, B stays fixed."""
    rng = np.random.default_rng(seed)
    n = xA_p.shape[0]
    prs = []
    for _ in range(n_perms):
        perm = perm_fn(rng)
        _, delta = procrustes(xA_p[perm], xB_p)
        Sigma = delta.T @ delta / n
        prs.append(participation_ratio(Sigma))
    return float(np.mean(prs)), float(np.std(prs))

# ===========================================================================
# end _compat
# ===========================================================================


ROLE_NAMES = {"D": "Director (xA)", "F": "Follower (xB)", "N": "Narrator (xN)"}
PAIRS = [("D", "F"), ("D", "N"), ("F", "N")]


def _git_sha() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_ROOT),
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def _assert_row_layout(sids: np.ndarray, turns: np.ndarray) -> int:
    """Rule 5: rows are scenario-major, turn-minor (row = T*episode + turn). Returns T."""
    T = int(turns.max()) + 1
    n = len(sids)
    if n % T:
        raise AssertionError(f"{n} rows is not a multiple of {T} turns")
    if not np.array_equal(turns, np.tile(np.arange(T), n // T)):
        raise AssertionError("turn_idx is not 0..T-1 repeating (turn-minor layout violated)")
    blocks = sids.reshape(-1, T)
    if not np.all(blocks == blocks[:, :1]):
        raise AssertionError("scenario_id changes within a T-row block (scenario-major violated)")
    if len(np.unique(blocks[:, 0])) != n // T:
        raise AssertionError("an episode appears in more than one block")
    return T


def _events_from_correct(correct_X: np.ndarray, correct_Y: np.ndarray, turns: np.ndarray) -> List[str]:
    """Same per-turn labelling as run_experiment.py (detect_event_exogenous, prev_event reset to
    'null' at each episode's turn 0), applied to a pair's correctness flags."""
    out, prev = [], "null"
    for cx, cy, t in zip(correct_X, correct_Y, turns):
        if t == 0:
            prev = "null"
        e = detect_event_exogenous(bool(cx), bool(cy), prev)
        out.append(e)
        prev = e
    return out


def analyze_pair(x1: np.ndarray, x2: np.ndarray, sids: np.ndarray, turns: np.ndarray,
                 events: List[str], args) -> Dict:
    x1c = center_by_scenario(x1, sids.tolist())
    x2c = center_by_scenario(x2, sids.tolist())
    m = grounding_metrics_from_activations(
        x1c, x2c, events, pca_threshold=args.pca_threshold, null_perms=args.n_perms,
        null_seed=args.seed, scenario_ids=sids.tolist(), n_boot=args.n_boot,
    )
    k = m["k"]
    # The PCA-projected inputs grounding_metrics_from_activations feeds its own null.
    x1_p = pca_filter(x1c, args.pca_threshold)[0][:, :k]
    x2_p = pca_filter(x2c, args.pca_threshold)[0][:, :k]
    n = len(sids)

    # Rule 4 consistency: our row null through pr_null must equal the estimator's stored null.
    row_mean, row_std = pr_null(x1_p, x2_p, lambda rng: rng.permutation(n), args.n_perms, args.seed)
    if abs(row_mean - m["null_mean"]) > 1e-6 or abs(row_std - m["null_std"]) > 1e-6:
        raise AssertionError(f"pr_null(row) {row_mean}/{row_std} != random_rotation_null "
                             f"{m['null_mean']}/{m['null_std']}")

    n_unpaired_box = []

    def turn_perm(rng):
        perm, nu = episode_permutation(sids, turns, rng)
        n_unpaired_box.append(nu)
        return perm

    turn_mean, turn_std = pr_null(x1_p, x2_p, turn_perm, args.n_perms, args.seed)

    def z(mu, sd):
        return float((mu - m["PR"]) / sd) if sd > 0 else float("nan")

    return dict(
        PR=m["PR"], PR_ci_lo=m["PR_ci_lo"], PR_ci_hi=m["PR_ci_hi"], k=k,
        r_F=m["frame_dim"], r_F_significant=m["frame_dim_significant"],
        r_F_elbow=m["frame_dim_elbow"],
        nulls=dict(
            row=dict(mean=m["null_mean"], std=m["null_std"], z=z(m["null_mean"], m["null_std"])),
            turn=dict(mean=turn_mean, std=turn_std, z=z(turn_mean, turn_std),
                      n_unpaired=int(max(n_unpaired_box) if n_unpaired_box else 0)),
        ),
        pr_significant_row=bool(m["pr_significant"]),
        canonical_corrs=m["canonical_corrs"],
        eigvals=m["eigvals"],
        event_counts=m["event_counts"],
    )


def run(args) -> Dict:
    t0 = time.time()
    rdir, ndir, out_dir = Path(args.results_dir), Path(args.narrator_dir), Path(args.out_dir)
    for d in (rdir, ndir):
        if out_dir.resolve() == d.resolve():
            raise ValueError("--out_dir must differ from the (read-only) input directories")
    out_dir.mkdir(parents=True, exist_ok=True)

    ev = load_events(str(rdir / "events.jsonl"))
    nev = load_events(str(ndir / "narrator_events.jsonl"))
    xA = np.load(rdir / f"xA_{args.act}.npy")
    xB = np.load(rdir / f"xB_{args.act}.npy")
    xN = np.load(ndir / f"xN_{args.act}.npy")
    if not (len(ev) == len(xA) == len(xB)):
        raise AssertionError(f"run dir rows disagree: events={len(ev)} xA={len(xA)} xB={len(xB)}")
    if len(nev) != len(xN):
        raise AssertionError(f"narrator rows disagree: events={len(nev)} xN={len(xN)}")

    sids_run = np.array([e["scenario_id"] for e in ev])
    turns_run = np.array([e["turn_idx"] for e in ev])
    _assert_row_layout(sids_run, turns_run)
    n = len(nev)
    if n > len(ev):
        raise AssertionError(f"narrator has {n} rows, run has only {len(ev)}")
    sids = np.array([e["scenario_id"] for e in nev])
    turns = np.array([e["turn_idx"] for e in nev])
    if not (np.array_equal(sids, sids_run[:n]) and np.array_equal(turns, turns_run[:n])):
        raise AssertionError("narrator (scenario_id, turn_idx) order != run's events.jsonl order")
    _assert_row_layout(sids, turns)
    if n < len(ev):
        print(f"WARNING: narrator covers {n} of {len(ev)} rows; restricting D and F to the first {n}.")
    xA, xB = xA[:n], xB[:n]
    ev = ev[:n]

    X = {"D": xA, "F": xB, "N": xN}
    gt_B = np.array([e["gt_B_at_turn"] for e in ev])
    correct = {
        "D": np.array([e["llm_A_predicts_B_knows"] == str(g) for e, g in zip(ev, gt_B)]),
        "F": np.array([e["llm_B_predicts_A_knows"] == str(g) for e, g in zip(ev, gt_B)]),
        "N": np.array([e["correct_N"] for e in nev], dtype=bool),
    }
    stored_events = [e["event_type"] for e in ev]
    if _events_from_correct(correct["D"], correct["F"], turns) != stored_events:
        raise AssertionError("recomputed D-F events disagree with events.jsonl")

    pairs: Dict[str, Dict] = {}
    for a, b in PAIRS:
        name = f"{a}-{b}"
        events = stored_events if (a, b) == ("D", "F") else \
            _events_from_correct(correct[a], correct[b], turns)
        tp = time.time()
        res = analyze_pair(X[a], X[b], sids, turns, events, args)
        res["seconds"] = time.time() - tp
        pairs[name] = res
        nr, nt = res["nulls"]["row"], res["nulls"]["turn"]
        print(f"{name}: PR={res['PR']:.3f}  k={res['k']}  r_F={res['r_F']}  "
              f"row null {nr['mean']:.3f}±{nr['std']:.3f} z={nr['z']:.2f}  "
              f"turn null {nt['mean']:.3f}±{nt['std']:.3f} z={nt['z']:.2f} "
              f"(n_unpaired={nt['n_unpaired']})  [{res['seconds']:.1f}s]")

    # Cross-check the D-F pair against the archived centered analysis when all rows are used.
    consistency: Dict = dict(pr_null_row_equals_random_rotation_null=True)
    stored_path = rdir / "analysis_centered.json"
    if args.act == "last" and n == len(sids_run) and stored_path.exists():
        with open(stored_path) as f:
            sm = json.load(f)["metrics"]
        df = pairs["D-F"]
        consistency["D-F_vs_analysis_centered"] = dict(
            PR=[df["PR"], sm["PR"]], k=[df["k"], sm["k"]], r_F=[df["r_F"], sm["frame_dim"]],
            null_mean=[df["nulls"]["row"]["mean"], sm["null_mean"]],
            null_std=[df["nulls"]["row"]["std"], sm["null_std"]],
            note="[this run, stored]; null equality requires --seed 0 --n_perms 500",
        )

    narr_meta = {}
    nres_path = ndir / "narrator_results.json"
    if nres_path.exists():
        with open(nres_path) as f:
            nres = json.load(f)
        narr_meta = dict(model_id=nres.get("model_id"), roles=nres.get("roles"),
                         accuracy_vs_gt_B_at_turn=nres.get("accuracy_vs_gt_B_at_turn"))

    out = dict(
        config=dict(centered=True, pca_threshold=args.pca_threshold, activation=args.act,
                    z_definition="(null_mean - PR) / null_std",
                    turn_null="_compat episode_permutation (no strata): episodes deranged "
                              "within turn; perm applied to the first role's rows"),
        pairs=pairs,
        accuracy_vs_gt_B_at_turn={r: float(correct[r].mean()) for r in ("D", "F", "N")},
        narrator_run=narr_meta,
        consistency=consistency,
        meta=dict(git_sha=_git_sha(), args=vars(args), wall_clock_s=time.time() - t0,
                  n_rows=int(n), k={p: pairs[p]["k"] for p in pairs}),
    )
    out_path = out_dir / "narrator_analysis.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}  ({time.time() - t0:.1f}s)")
    return out


def main():
    ap = argparse.ArgumentParser(description="WP-F: centered H1 on (D,F), (D,N), (F,N)")
    ap.add_argument("--results_dir", required=True, help="run_experiment.py run dir (read-only)")
    ap.add_argument("--narrator_dir", required=True, help="run_narrator.py output dir (read-only)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_perms", type=int, default=500)
    ap.add_argument("--n_boot", type=int, default=200,
                    help="Episode bootstrap for PR/canonical-corr CIs (as evaluate.py); not used for z.")
    ap.add_argument("--pca_threshold", type=float, default=0.95)
    ap.add_argument("--act", default="last",
                    help="Activation key: 'last' -> x?_last.npy, or e.g. 'context_end_L64' -> "
                         "x?_context_end_L64.npy.")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
