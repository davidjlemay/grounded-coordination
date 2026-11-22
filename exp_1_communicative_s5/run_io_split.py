"""
WP-C (rebuttal E7 / E6-zeta): I/O split, zeta margin, probe-direction projection.

Feasibility-level answer to "I and O are never recovered". All analysis is on the CENTERED
configuration (utils.grounding_estimator.center_by_scenario), final layer (xA_last/xB_last),
PCA at 0.95 variance -- exactly what evaluate.py --center_by_scenario feeds em_bootstrap.

Coordinates (read this first)
-----------------------------
em_bootstrap PCA-projects each role separately (pca_filter, scores U*s, truncated to
k = min(k_A, k_B)), fits Procrustes R with gen.procrustes(xA_p, xB_p) -- R maps A's PCA
coordinates onto B's (delta = R xA_p - xB_p) -- and identifies F_hat/I_hat/O_hat from delta.
So em_bootstrap(xA, xB) returns subspaces in **B's k-dim PCA coordinates** (not the ambient
d-dim space its refine_subspaces docstring claims). The role-swapped call em_bootstrap(xB, xA)
fits R' = R^T and returns subspaces in A's PCA coordinates; we map them into B's coordinates
with R. A's displacements and A's probe weights are mapped into B's coordinates the same way
(x -> R x). Every angle and projection below is computed in that one common k-space.

Dimensions
----------
r_F = frame_dim from the run's analysis_centered.json (what evaluate.py pins em_bootstrap to),
r_div = k - r_F, r_O = max(1, r_div // 2) (overridable), r_I = r_div - r_O (Thm 2(a): I_A is the
orthogonal complement of O_A within the divergent block). em_bootstrap itself does not take
r_I/r_O: refine_subspaces defaults to r_O = r_I = min(n_resolve, k) // 2, which for k = 9 is 4+4
inside a 2-dim divergent block, i.e. most of its I_hat/O_hat columns are null-space directions of
the projected resolve residual (they can lie in F_hat). We therefore keep em_bootstrap's F_hat
(and report its own default I_hat/O_hat's overlap with F_hat as a diagnostic) and redo the I/O
split with explicit (r_I, r_O) using refine_subspaces' own rule (top right-singular vectors of
the resolve-conditioned residual with F_hat projected out -> O; the next r_I -> I). A
consistency check calls refine_subspaces(..., r_I, r_O) directly and compares.

r_div = 0  -> nothing divergent; every I/O quantity is reported "not identifiable at this r_div".
r_div = 1  -> the divergent block is identified but cannot be split into nonempty I and O;
              block-level diagnostics are still reported, I/O ones are "not identifiable".

Usage
-----
  python -m exp_1_communicative_s5.run_io_split --results_dir <run> --out_dir <dir>
  python -m exp_1_communicative_s5.run_io_split --synthetic default --out_dir <dir>  # validation
  python -m exp_1_communicative_s5.run_io_split --synthetic c3 --out_dir <dir>       # positive control
"""
from __future__ import annotations

import argparse
import json
import math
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
    center_by_scenario,
    grounding_metrics_from_activations,
    pca_filter,
    procrustes,
)
from utils.subspace_id import em_bootstrap, refine_subspaces  # noqa: E402

NOT_ID = "not identifiable at this r_div"


# ---------------------------------------------------------------------------
# Linear-algebra helpers
# ---------------------------------------------------------------------------

def _orth(M: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if M is None or M.size == 0 or M.shape[1] == 0:
        return None
    Q, _ = np.linalg.qr(M)
    return Q


def principal_angles_deg(A: Optional[np.ndarray], B: Optional[np.ndarray]) -> Optional[List[float]]:
    """Principal angles (degrees, ascending) between span(A) and span(B); None if either is empty."""
    Qa, Qb = _orth(A), _orth(B)
    if Qa is None or Qb is None:
        return None
    s = np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), -1.0, 1.0)
    return np.degrees(np.arccos(s)).tolist()


def line_angle_deg(u: np.ndarray, S: Optional[np.ndarray]) -> Optional[float]:
    """Angle between the line span(u) and subspace span(S) = arccos ||P_S u|| / ||u||."""
    Q = _orth(S)
    if Q is None:
        return None
    u = u / np.linalg.norm(u)
    return float(np.degrees(np.arccos(np.clip(np.linalg.norm(Q.T @ u), 0.0, 1.0))))


def top_direction(D: np.ndarray, centered: bool) -> Optional[np.ndarray]:
    """Top right-singular vector of D (uncentered = second-moment, centered = covariance)."""
    if D.shape[0] < 2:
        return None
    X = D - D.mean(0) if centered else D
    _, s, Vt = np.linalg.svd(X, full_matrices=False)
    if s[0] <= 1e-12:
        return None
    return Vt[0]


def haar_line_angles(n_ambient: int, r_sub: int, n_draws: int, rng: np.random.Generator) -> Optional[np.ndarray]:
    """Angles (deg) between a Haar-random line and an r_sub-dim subspace in R^n_ambient.

    By rotation invariance this equals the distribution for two independent Haar subspaces of
    dims (1, r_sub); we fix the subspace to the first r_sub coordinates and draw the line.
    """
    if r_sub < 1 or n_ambient < 1 or r_sub > n_ambient:
        return None
    U = rng.standard_normal((n_draws, n_ambient))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.linalg.norm(U[:, :r_sub], axis=1), 0.0, 1.0)))


def _ref_summary(obs: Optional[float], ref: Optional[np.ndarray]) -> Dict:
    if obs is None or ref is None:
        return dict(observed_deg=obs, status=NOT_ID if obs is None else "no reference")
    return dict(
        observed_deg=obs,
        haar_mean_deg=float(ref.mean()),
        haar_p05_deg=float(np.percentile(ref, 5)),
        haar_median_deg=float(np.median(ref)),
        # Percentile of the observed angle within the Haar distribution: small = more aligned
        # than chance. This is also the one-sided p-value for "aligned beyond chance".
        observed_percentile=float(100.0 * np.mean(ref <= obs)),
    )


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _assert_row_layout(events: List[Dict]) -> Tuple[np.ndarray, np.ndarray, int]:
    """Rows must be scenario-major, turn-minor: row = n_turns * episode + turn (plan §1 rule 5)."""
    sids = np.array([e["scenario_id"] for e in events])
    turns = np.array([int(e["turn_idx"]) for e in events])
    n_turns = int(turns.max()) + 1
    n = len(events)
    assert n % n_turns == 0, f"{n} rows not divisible by n_turns={n_turns}"
    assert np.array_equal(turns, np.tile(np.arange(n_turns), n // n_turns)), "turn_idx is not turn-minor"
    blocks = sids.reshape(-1, n_turns)
    assert (blocks == blocks[:, :1]).all(), "scenario_id changes within a turn block"
    assert len(np.unique(blocks[:, 0])) == n // n_turns, "a scenario_id appears in more than one block"
    return sids, turns, n_turns


def load_run(results_dir: Path) -> Dict:
    xA = np.load(results_dir / "xA_last.npy")
    xB = np.load(results_dir / "xB_last.npy")
    labels = np.load(results_dir / "events.npy", allow_pickle=True).tolist()
    events = load_events(str(results_dir / "events.jsonl"))
    assert len(events) == len(xA) == len(xB) == len(labels), (
        f"row mismatch: events.jsonl={len(events)} xA={len(xA)} xB={len(xB)} events.npy={len(labels)}")
    sids, turns, n_turns = _assert_row_layout(events)
    # evaluate.py feeds em_bootstrap events.npy; make sure it is the same as events.jsonl.
    jl = [e["event_type"] for e in events]
    n_mismatch = int(sum(a != b for a, b in zip(labels, jl)))
    assert n_mismatch == 0, f"events.npy and events.jsonl event_type disagree on {n_mismatch} rows"
    y = None
    if "gt_B_at_turn" in events[0]:
        y = np.array([bool(e["gt_B_at_turn"]) for e in events], dtype=int)
    return dict(xA=xA, xB=xB, labels=labels, scenario_ids=sids, turn_idx=turns, n_turns=n_turns, y_probe=y)


def frame_dim_for_run(results_dir: Optional[Path], analysis_json: Optional[Path],
                      xA_c: np.ndarray, xB_c: np.ndarray, labels: List[str], scenario_ids,
                      n_perms: int, seed: int) -> Tuple[int, Optional[int], str]:
    """r_F exactly as evaluate.py pins it: metrics['frame_dim'] of the centered analysis."""
    if analysis_json is not None and not Path(analysis_json).exists():
        raise FileNotFoundError(f"--analysis_json {analysis_json} does not exist")
    path = analysis_json or (results_dir / "analysis_centered.json" if results_dir else None)
    if path is not None and Path(path).exists():
        with open(path) as f:
            m = json.load(f)["metrics"]
        return int(m["frame_dim"]), int(m["k"]), f"read from {path}"
    m = grounding_metrics_from_activations(xA_c, xB_c, labels, null_perms=n_perms, null_seed=seed,
                                           scenario_ids=list(scenario_ids), n_boot=20)
    return int(m["frame_dim"]), int(m["k"]), f"recomputed (grounding_metrics_from_activations, null_perms={n_perms})"


# ---------------------------------------------------------------------------
# I/O split (explicit r_I, r_O; same rule as refine_subspaces)
# ---------------------------------------------------------------------------

def split_io(delta: np.ndarray, labels: List[str], F_hat: np.ndarray, r_I: int, r_O: int) -> Dict:
    lab = np.asarray(labels)
    res_mask = lab == "resolve"
    k = delta.shape[1]
    P_F = F_hat @ F_hat.T
    D = delta[res_mask] - delta[res_mask] @ P_F
    out = dict(n_resolve=int(res_mask.sum()))
    if res_mask.sum() < 2:
        out.update(status="fewer than 2 resolve rows", I=None, O=None)
        return out
    _, s, Vt = np.linalg.svd(D, full_matrices=False)
    out["resolve_residual_singular_values"] = s[: max(1, k - F_hat.shape[1])].tolist()
    O = Vt[:r_O].T
    I = Vt[r_O:r_O + r_I].T
    # Rank check: the I columns must carry resolve-residual mass, else they are arbitrary.
    n_pos = int((s > 1e-8 * max(s[0], 1e-30)).sum())
    out["rank_resolve_residual_offF"] = n_pos
    out["status"] = "ok" if n_pos >= r_O + r_I else (
        f"projected resolve residual has rank {n_pos} < r_O + r_I = {r_O + r_I}; trailing columns arbitrary")
    out.update(I=I, O=O)
    return out


def run_em(xA_c: np.ndarray, xB_c: np.ndarray, labels: List[str], r_F: int, n_iter: int,
           pca_threshold: float, r_I: int, r_O: int) -> Dict:
    """em_bootstrap for (first, second) = (xA_c, xB_c). Subspaces in second's PCA coords."""
    p1, k1 = pca_filter(xA_c, pca_threshold)
    p2, k2 = pca_filter(xB_c, pca_threshold)
    k = min(k1, k2)
    if r_F >= 1:
        bs = em_bootstrap(xA_c, xB_c, labels, n_iter=n_iter, r_F=r_F, pca_threshold=pca_threshold)
        assert bs["k"] == k
    else:
        # em_bootstrap cannot run with r_F = 0 (its convergence check takes min() of an empty
        # spectrum); with no frame, F_hat is empty and the whole k-space is divergent.
        bs = dict(F_hat=np.zeros((k, 0)), I_hat=np.zeros((k, 0)), O_hat=np.zeros((k, 0)),
                  converged=False, n_iters_to_converge=0, angle_history=[], k=k,
                  note="r_F = 0: em_bootstrap not run")
    p1, p2 = p1[:, :k], p2[:, :k]
    R, delta = procrustes(p1, p2)
    F = bs["F_hat"]
    out = dict(bs=bs, k=k, R=R, delta=delta, p1=p1, p2=p2, F=F)
    # Diagnostic: em_bootstrap's own default I_hat/O_hat (r_O = r_I = min(n_res, k)//2).
    PF = F @ F.T
    for nm in ("I_hat", "O_hat"):
        M = bs[nm]
        out[f"em_default_{nm}_dim"] = int(M.shape[1])
        out[f"em_default_{nm}_sqnorm_frac_in_F"] = (
            float(np.linalg.norm(PF @ M) ** 2 / max(np.linalg.norm(M) ** 2, 1e-30)) if M.shape[1] else None)
    if r_I >= 1 and r_O >= 1:
        sp = split_io(delta, labels, F, r_I, r_O)
        out["split"] = sp
        # Consistency with the library: refine_subspaces with explicit (r_I, r_O) from this F.
        F_new, I_lib, O_lib = refine_subspaces(p1, p2, delta, labels, F, r_I=r_I, r_O=r_O)
        out["consistency_vs_refine_subspaces"] = dict(
            F_max_angle_deg=_max(principal_angles_deg(F, F_new)),
            I_max_angle_deg=_max(principal_angles_deg(sp["I"], I_lib)),
            O_max_angle_deg=_max(principal_angles_deg(sp["O"], O_lib)),
        )
    else:
        out["split"] = dict(status=NOT_ID, I=None, O=None)
    return out


def _max(x):
    return None if x is None else float(max(x))


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------

def io_split_analysis(xA_c: np.ndarray, xB_c: np.ndarray, labels: List[str], scenario_ids: np.ndarray,
                      turn_idx: np.ndarray, n_turns: int, r_F: int, *, y_probe: Optional[np.ndarray],
                      seed: int, n_haar: int, pca_threshold: float, n_iter: int,
                      r_O_override: Optional[int], eta: float, alpha: float,
                      truth: Optional[Dict[str, np.ndarray]] = None) -> Dict:
    rng = np.random.default_rng(seed)
    labels = list(labels)
    lab = np.asarray(labels)

    # Dimensions. k from pca_filter exactly as em_bootstrap computes it.
    kA = pca_filter(xA_c, pca_threshold)[1]
    kB = pca_filter(xB_c, pca_threshold)[1]
    k = min(kA, kB)
    r_F = int(min(r_F, k))
    r_div = k - r_F
    if r_div >= 2:
        r_O = int(r_O_override) if r_O_override else max(1, r_div // 2)
        r_O = min(max(r_O, 1), r_div - 1)
        r_I = r_div - r_O
    else:
        r_O = r_I = 0
    dims = dict(k=k, k_A=kA, k_B=kB, r_F=r_F, r_div=r_div, r_I=r_I, r_O=r_O,
                io_split_identifiable=bool(r_div >= 2),
                note=("" if r_div >= 2 else NOT_ID + (" (r_div=0: no divergent block)" if r_div == 0
                                                       else " (r_div=1: block cannot be split into nonempty I and O)")))

    # em_bootstrap both ways.
    AB = run_em(xA_c, xB_c, labels, r_F, n_iter, pca_threshold, r_I, r_O)   # B coords
    BA = run_em(xB_c, xA_c, labels, r_F, n_iter, pca_threshold, r_I, r_O)   # A coords
    R = AB["R"]                         # A-PCA -> B-PCA
    assert AB["k"] == BA["k"] == k
    F = AB["F"]                          # F_hat in B coords
    F_div = None
    if r_div >= 1:
        # Divergent block = orthogonal complement of F_hat in k-space.
        Qfull, _ = np.linalg.qr(np.concatenate([F, np.eye(k)], axis=1))
        F_div = Qfull[:, r_F:k] if r_F > 0 else np.eye(k)
    I_A, O_A = AB["split"]["I"], AB["split"]["O"]
    I_B = None if BA["split"]["I"] is None else R @ BA["split"]["I"]
    O_B = None if BA["split"]["O"] is None else R @ BA["split"]["O"]
    F_from_swap = R @ BA["F"]

    em_info = {}
    for nm, d in (("A_on_B", AB), ("B_on_A", BA)):
        em_info[nm] = dict(
            converged=bool(d["bs"]["converged"]), n_iters=int(d["bs"]["n_iters_to_converge"]),
            angle_history=[float(a) for a in d["bs"]["angle_history"]],
            em_default_I_hat_dim=d["em_default_I_hat_dim"], em_default_O_hat_dim=d["em_default_O_hat_dim"],
            em_default_I_hat_sqnorm_frac_in_F=d["em_default_I_hat_sqnorm_frac_in_F"],
            em_default_O_hat_sqnorm_frac_in_F=d["em_default_O_hat_sqnorm_frac_in_F"],
            split_status=d["split"].get("status"),
            resolve_residual_singular_values=d["split"].get("resolve_residual_singular_values"),
            consistency_vs_refine_subspaces=d.get("consistency_vs_refine_subspaces"),
        )
    em_info["R_from_swap_is_RT_max_abs_err"] = float(np.abs(BA["R"] - R.T).max())
    # Role-swap symmetry: delta' = R^T xB_p - xA_p = -R^T delta, so the swapped run's subspaces
    # mapped back with R should coincide with the forward run's. Reported, not assumed.
    em_info["swap_symmetry_max_angle_deg"] = dict(
        F=_max(principal_angles_deg(F, F_from_swap)),
        I_B_vs_I_A=_max(principal_angles_deg(I_B, I_A)),
        O_B_vs_O_A=_max(principal_angles_deg(O_B, O_A)),
        I_B_vs_O_A=(None if I_B is None else principal_angles_deg(I_B, O_A)),
    )


    # ---- Theorem 2(a): A's displacement across disagree -> resolve transitions ----
    nT = n_turns
    labs2 = lab.reshape(-1, nT)
    pairs = [(e * nT + t, e * nT + t + 1) for e in range(labs2.shape[0]) for t in range(nT - 1)
             if labs2[e, t] == "disagree" and labs2[e, t + 1] == "resolve"]
    n_trans = len(pairs)
    n_ep_trans = len({p[0] // nT for p in pairs})
    thm2a: Dict = dict(n_transitions=n_trans, n_episodes_with_transition=n_ep_trans,
                       transitions_by_turn={str(t): int(sum(1 for p in pairs if p[0] % nT == t)) for t in range(nT - 1)})
    D_A = None
    # Candidate I_B estimates (both in B coords):
    #   "em":     role-swapped em_bootstrap + explicit split (the plan's definition). Because the
    #             split is computed from the shared residual delta, it is role-swap symmetric
    #             (I_B_em == I_A_em up to R); see em.swap_symmetry_max_angle_deg.
    #   "motion": Thm 2(a) applied to B itself: O_B = top-r_O direction of B's own disagree->resolve
    #             displacement within the divergent block, I_B = its complement in the block. This
    #             uses B's rows only, so comparing it with A's displacement is not circular.
    I_B_cands: Dict[str, Optional[np.ndarray]] = {"em": I_B, "motion": None}
    O_B_cands: Dict[str, Optional[np.ndarray]] = {"em": O_B, "motion": None}
    if n_trans >= 2:
        pA, pB = AB["p1"], AB["p2"]                    # A's / B's PCA coords
        src, dst = [p for p, _ in pairs], [q for _, q in pairs]
        D_A = (pA[dst] - pA[src]) @ R.T                # -> B coords
        D_B = pB[dst] - pB[src]
        if F_div is not None and r_div >= 2:
            _, _, Vb = np.linalg.svd(D_B @ F_div, full_matrices=True)
            O_B_cands["motion"] = F_div @ Vb[:r_O].T
            I_B_cands["motion"] = F_div @ Vb[r_O:r_div].T
        thm2a["mean_displacement_norm"] = float(np.linalg.norm(D_A, axis=1).mean())
        thm2a["mean_displacement_sqnorm_frac_in_F"] = float(
            (np.linalg.norm(D_A @ F, axis=1) ** 2).sum() / max((np.linalg.norm(D_A, axis=1) ** 2).sum(), 1e-30))
        thm2a["chance_sqnorm_frac_in_F"] = r_F / k
        thm2a["I_B_em_vs_I_B_motion_deg"] = principal_angles_deg(I_B_cands["em"], I_B_cands["motion"])
        refs = {nm: haar_line_angles(k, r, n_haar, rng) for nm, r in
                (("I_B", r_I), ("O_B", r_O), ("F", r_F), ("div", r_div))}
        refs_block = {nm: haar_line_angles(r_div, r, n_haar, rng) for nm, r in (("I_B", r_I), ("O_B", r_O))}
        for mode in ("uncentered", "centered"):
            u = top_direction(D_A, centered=(mode == "centered"))
            if u is None:
                thm2a[mode] = dict(status="degenerate displacements")
                continue
            blk: Dict = dict(full_k_space=dict(
                angle_to_F=_ref_summary(line_angle_deg(u, F), refs["F"]),
                angle_to_divergent_block=_ref_summary(line_angle_deg(u, F_div), refs["div"]),
            ))
            ud = None
            if F_div is not None and r_div >= 2:
                ud = top_direction(D_A @ F_div, centered=(mode == "centered"))
            blk["divergent_block_projected"] = dict() if ud is not None else dict(status=NOT_ID)
            for cn in ("em", "motion"):
                IB, OB = I_B_cands[cn], O_B_cands[cn]
                blk["full_k_space"][f"angle_to_I_B_{cn}"] = _ref_summary(line_angle_deg(u, IB), refs["I_B"])
                blk["full_k_space"][f"angle_to_O_B_{cn}"] = _ref_summary(line_angle_deg(u, OB), refs["O_B"])
                if ud is not None:
                    # Paper's literal statement: the change in A's *divergent-block* representation.
                    u_blk = F_div @ ud
                    blk["divergent_block_projected"][f"angle_to_I_B_{cn}"] = _ref_summary(line_angle_deg(u_blk, IB), refs_block["I_B"])
                    blk["divergent_block_projected"][f"angle_to_O_B_{cn}"] = _ref_summary(line_angle_deg(u_blk, OB), refs_block["O_B"])
            if ud is not None:
                blk["divergent_block_projected"]["angle_to_em_O_A"] = line_angle_deg(F_div @ ud, O_A)
            if truth:
                blk["truth"] = {f"angle_to_true_{nm}": _ref_summary(line_angle_deg(u, S), haar_line_angles(k, S.shape[1], n_haar, rng))
                                for nm, S in truth.items()}
            thm2a[mode] = blk
    else:
        thm2a["status"] = f"only {n_trans} disagree->resolve transitions; not estimable"

    # ---- zeta-hat and n_needed(C3) ----
    # zeta_hat := mean over disagree->resolve transitions i of cos(D_i, P_{I_B} D_i)
    #           = mean_i ||P_{I_B} D_i|| / ||D_i||   (D_i = A's displacement in B coords).
    # "divergent_block" variant replaces ||D_i|| by ||P_div D_i|| (the paper's "change in A's
    # divergent-block representation"). n_needed_C3 = ceil((r_div + log(1/alpha)) / (zeta^2 eta^2)).
    zeta: Dict = dict(eta=eta, alpha=alpha, n_resolve=int((lab == "resolve").sum()),
                      primary="em / full_k_space")
    log_term = math.log(1.0 / alpha)
    zeta["n_needed_C3_zeta1_rdiv"] = int(math.ceil((r_div + log_term) / eta ** 2))
    if D_A is not None and r_div >= 2:
        nrm = np.linalg.norm(D_A, axis=1)
        nrm_div = np.linalg.norm(D_A @ F_div, axis=1)
        haar_k = np.cos(np.radians(haar_line_angles(k, r_I, n_haar, rng)))
        haar_blk = np.cos(np.radians(haar_line_angles(r_div, r_I, n_haar, rng)))

        def _nn(z):
            return None if z <= 0 else int(math.ceil((r_div + log_term) / (z ** 2 * eta ** 2)))

        for cn in ("em", "motion"):
            QI = _orth(I_B_cands[cn])
            if QI is None:
                zeta[cn] = dict(status=NOT_ID)
                continue
            proj = np.linalg.norm(D_A @ QI, axis=1)
            zeta[cn] = {}
            for nm, den, ch in (("full_k_space", nrm, haar_k), ("divergent_block", nrm_div, haar_blk)):
                ok = den > 1e-12
                c = proj[ok] / den[ok]
                z = float(c.mean())
                nn = _nn(z)
                zeta[cn][nm] = dict(
                    zeta_hat=z, zeta_hat_median=float(np.median(c)), n_displacements=int(ok.sum()),
                    chance_mean_cos=float(ch.mean()),
                    n_needed_C3=nn, C3_pass=(None if nn is None else bool(zeta["n_resolve"] >= nn)),
                )
    else:
        zeta["status"] = NOT_ID if r_div < 2 else "no displacements"

    # ---- Probe-direction projection ----
    probe: Dict = dict()
    if y_probe is None:
        probe["status"] = "no gt_B_at_turn labels"
    elif len(np.unique(y_probe)) < 2:
        probe["status"] = "gt_B_at_turn is single-class"
    else:
        from sklearn.linear_model import LogisticRegression
        from exp_1_communicative_s5.probe_layer_position import _fit_probe_cv
        Uh = rng.standard_normal((n_haar, k))
        Uh /= np.linalg.norm(Uh, axis=1, keepdims=True)
        haar_frac = (Uh[:, :r_F] ** 2).sum(1) if r_F > 0 else np.zeros(n_haar)
        for role, Xp, to_B in (("A", AB["p1"], R), ("B", AB["p2"], np.eye(k))):
            clf = LogisticRegression(max_iter=2000, C=1.0)   # _fit_probe_cv's settings
            clf.fit(Xp, y_probe)
            w = to_B @ clf.coef_[0]
            wn2 = float(w @ w)
            fr = float(np.linalg.norm(F.T @ w) ** 2 / wn2) if r_F > 0 else 0.0
            entry = dict(
                cv_auc=_fit_probe_cv(Xp, y_probe, np.asarray(scenario_ids)),
                weight_sqnorm_frac_in_F=fr,
                chance_r_F_over_k=r_F / k,
                haar_percentile=float(100.0 * np.mean(haar_frac <= fr)),
                weight_sqnorm_frac_in_I_B=(None if I_B is None else float(np.linalg.norm(_orth(I_B).T @ w) ** 2 / wn2)),
                weight_sqnorm_frac_in_O_B=(None if O_B is None else float(np.linalg.norm(_orth(O_B).T @ w) ** 2 / wn2)),
                chance_r_I_over_k=r_I / k, chance_r_O_over_k=r_O / k,
            )
            probe[role] = entry
        probe["label"] = "gt_B_at_turn"
        probe["space"] = "centered PCA scores (U*s, not whitened) of each role, mapped to B's PCA coords with R"

    out = dict(dims=dims, em=em_info, theorem2a=thm2a, zeta=zeta, probe=probe)
    if truth:
        out["truth_recovery"] = {
            f"{est}_hat_vs_true_{nm}_deg": principal_angles_deg(E, S)
            for est, E in (("F", F), ("I_A", I_A), ("O_A", O_A), ("I_B", I_B), ("O_B", O_B))
            for nm, S in truth.items()}
    return out


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------

def _pca_basis(X: np.ndarray, k: int) -> np.ndarray:
    """Basis [d, k] whose coordinates are pca_filter's scores (same SVD, same signs)."""
    Xc = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Vt[:k].T


def _c3_dataset(n_episodes: int, seed: int) -> Dict:
    """Positive control that satisfies C3 by construction (paper eq. A.1, R_true = I).

    Loadings: F = Q_F for both; A: a -> q1 (I_A), b_hat -> q2 (O_A); B: b -> q2 (I_B), a_hat -> q1 (O_B).
    Intentions a_t, b_t vary within the episode (an episode-constant intention would be removed by
    center_by_scenario, leaving I_B with no variance in B's centered rows). Each model of the other
    tracks the partner's current intention plus an episode-level error that is large at the
    disagree turn and shrinks (x0.2) at the resolve turn, so A's disagree->resolve motion lies
    mostly in O_A = I_B (A's own a_t also jitters, with smaller amplitude). Turn schedule: null,
    disagree, resolve, agree|disagree (as the real task).
    """
    rng = np.random.default_rng(seed)
    r_F, n_noise = 2, 10
    d = r_F + 2 + n_noise
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    QF, q1, q2, QN = Q[:, :r_F], Q[:, r_F], Q[:, r_F + 1], Q[:, r_F + 2:]
    g = rng.standard_normal((4, r_F)) * 0.3          # population turn offset in F (survives centering)
    rows_A, rows_B, ev = [], [], []
    for i in range(n_episodes):
        f = rng.standard_normal(r_F) * np.sqrt(5.0)
        a_t = rng.standard_normal() + rng.standard_normal(4) * 0.5     # within-episode jitter
        b_t = rng.standard_normal() + rng.standard_normal(4) * 0.5
        eA, eB = rng.standard_normal() * 1.2, rng.standard_normal() * 1.2   # errors in b_hat, a_hat
        br = "agree" if rng.random() < 0.6 else "disagree"
        shrink = {0: 1.0, 1: 1.0, 2: 0.2, 3: 0.05 if br == "agree" else 0.8}
        for t in range(4):
            bh, ah = b_t[t] + shrink[t] * eA, a_t[t] + shrink[t] * eB
            fr = QF @ (f + g[t])
            xa = fr + q1 * a_t[t] + q2 * bh + QN @ (rng.standard_normal(n_noise) * 0.03) + rng.standard_normal(d) * 0.02
            xb = fr + q2 * b_t[t] + q1 * ah + QN @ (rng.standard_normal(n_noise) * 0.03) + rng.standard_normal(d) * 0.02
            rows_A.append(xa)
            rows_B.append(xb)
            ev.append(dict(scenario_id=f"c3_{i:06d}", turn_idx=t,
                           event_type={0: "null", 1: "disagree", 2: "resolve", 3: br}[t]))
    return dict(xA=np.array(rows_A), xB=np.array(rows_B), events=ev,
                true=dict(F=QF, I_A=q1[:, None], O_A=q2[:, None], I_B=q2[:, None], O_B=q1[:, None]))


def _default_dataset(seed: int) -> Dict:
    from exp_1_communicative_s5.synthetic_generator import generate, SyntheticSpec
    ds = generate(SyntheticSpec(seed=seed))
    s = ds.spec
    QF = ds.Q[:, :s.r_F]
    QI = ds.Q[:, s.r_F:s.r_F + s.r_I]
    QO = ds.Q[:, s.r_F + s.r_I:s.k_true]
    # synthetic_generator's convention (its comment in generate()): Q_I carries a_t for A and
    # a_hat_t for B; Q_O carries b_hat_t for A and b_t for B. So I_A = Q_I, O_A = Q_O, and B's
    # intention subspace I_B = Q_O, O_B = Q_I (R_true = I). Note B's rows carry zeros on both.
    return dict(xA=ds.xA, xB=ds.xB, events=ds.events_log,
                true=dict(F=QF, I_A=QI, O_A=QO, I_B=QO, O_B=QI, Q_I_columns=QI))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _git_sha() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_ROOT), text=True).strip()
    except Exception:
        return None


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", type=Path, help="Run directory (read-only).")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--analysis_json", type=Path, default=None,
                    help="analysis_centered.json to read frame_dim from (default: <results_dir>/analysis_centered.json; "
                         "recomputed if absent).")
    ap.add_argument("--synthetic", choices=["default", "c3"], default=None,
                    help="Run on a synthetic fixture instead of --results_dir.")
    ap.add_argument("--synthetic_episodes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_perms", type=int, default=500, help="Only used if frame_dim must be recomputed.")
    ap.add_argument("--n_haar", type=int, default=10000)
    ap.add_argument("--n_iter_bootstrap", type=int, default=10)
    ap.add_argument("--pca_threshold", type=float, default=0.95)
    ap.add_argument("--r_O", type=int, default=None, help="Override r_O (default max(1, r_div // 2)).")
    ap.add_argument("--eta", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out_name", default="io_split.json")
    args = ap.parse_args()
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    truth_k = None
    if args.synthetic:
        ds = _c3_dataset(args.synthetic_episodes, args.seed) if args.synthetic == "c3" else _default_dataset(args.seed)
        events = ds["events"]
        sids, turns, n_turns = _assert_row_layout(events)
        run = dict(xA=ds["xA"], xB=ds["xB"], labels=[e["event_type"] for e in events],
                   scenario_ids=sids, turn_idx=turns, n_turns=n_turns, y_probe=None)
        truth_k = ds["true"]
    else:
        if args.results_dir is None:
            ap.error("--results_dir or --synthetic is required")
        if args.out_dir.resolve() == args.results_dir.resolve():
            ap.error("--out_dir must not be the run directory")
        run = load_run(args.results_dir)

    xA_c = center_by_scenario(run["xA"], list(run["scenario_ids"]))
    xB_c = center_by_scenario(run["xB"], list(run["scenario_ids"]))
    r_F, k_stored, r_F_src = frame_dim_for_run(
        None if args.synthetic else args.results_dir, args.analysis_json, xA_c, xB_c, run["labels"],
        run["scenario_ids"], args.n_perms, args.seed)

    truth = None
    truth_capture = None
    if truth_k is not None:
        # Ground-truth ambient subspaces -> common (B-PCA) coords, two ways: (i) through B's PCA
        # basis; (ii) through A's PCA basis then R (where A's copy of that ambient direction lands).
        # They agree only if both roles' PCA retained the direction; capture = ||V^T S||_F^2 / r.
        pA_, kA_ = pca_filter(xA_c, args.pca_threshold)
        pB_, kB_ = pca_filter(xB_c, args.pca_threshold)
        k = min(kA_, kB_)
        R_, _ = procrustes(pA_[:, :k], pB_[:, :k])
        VA, VB = _pca_basis(xA_c, k), _pca_basis(xB_c, k)
        truth, truth_capture = {}, {}
        for nm, S in truth_k.items():
            if nm.startswith("Q_"):
                continue
            truth[f"{nm}_viaBpca"] = VB.T @ S
            truth[f"{nm}_viaApca_R"] = R_ @ (VA.T @ S)
            truth_capture[nm] = dict(B_pca=float(np.linalg.norm(VB.T @ S) ** 2 / S.shape[1]),
                                     A_pca=float(np.linalg.norm(VA.T @ S) ** 2 / S.shape[1]))

    res = io_split_analysis(
        xA_c, xB_c, run["labels"], run["scenario_ids"], run["turn_idx"], run["n_turns"], r_F,
        y_probe=run["y_probe"], seed=args.seed, n_haar=args.n_haar, pca_threshold=args.pca_threshold,
        n_iter=args.n_iter_bootstrap, r_O_override=args.r_O, eta=args.eta, alpha=args.alpha, truth=truth)
    if truth_capture is not None:
        res["truth_capture_by_pca"] = truth_capture
    if k_stored is not None and k_stored != res["dims"]["k"]:
        raise AssertionError(f"k from analysis json ({k_stored}) != recomputed k ({res['dims']['k']})")

    lab = np.asarray(run["labels"])
    res["event_counts"] = {e: int((lab == e).sum()) for e in ("agree", "disagree", "resolve", "null")}
    res["meta"] = dict(
        git_sha=_git_sha(), args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        wall_clock_s=round(time.time() - t0, 2), n_rows=int(len(lab)), k=res["dims"]["k"],
        d=int(run["xA"].shape[1]), r_F_source=r_F_src, configuration="centered, final layer, PCA 0.95",
    )
    out_path = args.out_dir / args.out_name
    with open(out_path, "w") as f:
        json.dump(_jsonable(res), f, indent=2)
    print(f"wrote {out_path} in {res['meta']['wall_clock_s']} s")
    print(json.dumps(_jsonable(dict(dims=res["dims"], zeta=res["zeta"])), indent=1)[:3000])


if __name__ == "__main__":
    main()
