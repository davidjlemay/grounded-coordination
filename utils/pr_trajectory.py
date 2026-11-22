"""
Per-turn (communicative-time) trajectory of the grounding estimator, for the H2 sawtooth test.

grounding_estimator.grounding_metrics_from_activations pools the whole dataset into a single
PR value. This module instead tracks how the alignment residual evolves *across turns* within
the scripted multi-turn dialogues, which is what H2's sawtooth prediction (main text §3;
Appendix A §A.5-A.6) is actually about.

Turn order and event type in the current testbed (mirror-task dialogues) are scripted, not
free-running: every scenario runs disagree -> disagree -> resolve -> {agree | disagree}, with
the final turn forking per scenario. So "the trajectory" here is a population-level readout at
each turn_idx (PR needs an ensemble of samples to define a covariance), split by the branch
each scenario ends up on at the final turn -- rather than a single long continuous interaction.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .grounding_estimator import pca_filter, participation_ratio, procrustes


def branch_labels_from_events(events_log: List[Dict]) -> np.ndarray:
    """Per-row branch label = event_type logged at each scenario's final turn_idx (the
    agree/disagree outcome the scenario ends up on). Row order matches events_log, i.e. the
    same xA/xB row order used everywhere else in this module.
    """
    turn_idx = np.array([e["turn_idx"] for e in events_log])
    scenario_id = np.array([e["scenario_id"] for e in events_log])
    last_turn = int(turn_idx.max())
    branch_by_scenario = {
        e["scenario_id"]: e["event_type"] for e in events_log if e["turn_idx"] == last_turn
    }
    return np.array([branch_by_scenario[s] for s in scenario_id])


def _validate_resolve_schedule(traj: Dict, resolve_t: int, pre_resolve_t: int, final_t: int) -> None:
    """verify_h2_turns/verify_h2_magnitude locate the resolve turn as turns[-2] (and the branch
    fork at turns[-1]), which only holds for the scripted disagree->disagree->resolve->{agree|
    disagree} schedule documented in the module docstring. Other generators added alongside this
    (mirror_task_generator_asymmetric.py, egocentric_probe_generator.py) may use a different turn
    count or resolve-turn position, in which case these fixed offsets would silently index the
    wrong turns and report a confident but meaningless H2 verdict. Check the actual logged
    event_type at the assumed positions and fail loudly instead.
    """
    disagree_dom = traj["disagree"]["dominant_event"]
    if disagree_dom[resolve_t] != "resolve":
        raise ValueError(
            f"Assumed resolve turn {resolve_t} (turns[-2]) has dominant_event "
            f"'{disagree_dom[resolve_t]}' on the 'disagree' branch, not 'resolve' -- this "
            f"scenario set does not follow the scripted disagree->disagree->resolve->{{agree|"
            f"disagree}} turn schedule verify_h2_turns/verify_h2_magnitude assume. Do not trust "
            f"a result computed with the fixed turns[-2]/turns[-3]/turns[-1] offsets on this data."
        )
    if disagree_dom[final_t] != "disagree":
        raise ValueError(
            f"Assumed final turn {final_t} (turns[-1]) has dominant_event "
            f"'{disagree_dom[final_t]}' on the 'disagree' branch, not 'disagree' -- turn "
            f"schedule assumption violated (see verify_h2_turns docstring)."
        )
    agree_dom = traj["agree"]["dominant_event"]
    if agree_dom[final_t] != "agree":
        raise ValueError(
            f"Assumed final turn {final_t} (turns[-1]) has dominant_event "
            f"'{agree_dom[final_t]}' on the 'agree' branch, not 'agree' -- turn schedule "
            f"assumption violated (see verify_h2_turns docstring)."
        )


def _global_pca_procrustes(xA: np.ndarray, xB: np.ndarray, pca_threshold: float) -> tuple:
    """Shared PCA-project-then-Procrustes-align step, fit once on the full pooled data.

    Used by every turn-conditioned diagnostic in this module so they all operate on the exact
    same k-dim space and alignment -- in particular so that an externally-supplied frame basis
    (e.g. em_bootstrap's F_hat, used by compute_turn_frame_coordination) lines up with delta's
    coordinate system.
    """
    xA_p, _ = pca_filter(xA, pca_threshold)
    xB_p, _ = pca_filter(xB, pca_threshold)
    k = min(xA_p.shape[1], xB_p.shape[1])
    xA_p, xB_p = xA_p[:, :k], xB_p[:, :k]
    _, delta = procrustes(xA_p, xB_p)
    return xA_p, xB_p, delta, k


def _bootstrap_pr_ci(delta_masked: np.ndarray, n_boot: int = 200, seed: int = 0) -> tuple:
    """Row-level bootstrap CI for PR within one (turn, branch) slice.

    Each scenario contributes exactly one row per turn, so scenario- and row-level resampling
    coincide within a single turn slice -- no need for the scenario-grouped bootstrap here.
    """
    n = delta_masked.shape[0]
    if n < 4:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    prs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        d = delta_masked[idx]
        d = d - d.mean(axis=0)  # mean-center: see compute_turn_pr_trajectory
        Sigma = d.T @ d / n
        prs.append(participation_ratio(Sigma))
    return float(np.percentile(prs, 2.5)), float(np.percentile(prs, 97.5))


def compute_turn_pr_trajectory(
    xA: np.ndarray,
    xB: np.ndarray,
    events_log: List[Dict],
    pca_threshold: float = 0.95,
    n_boot: int = 200,
    boot_seed: int = 0,
) -> Dict:
    """PR and mean residual norm at each turn_idx, split by each scenario's final-turn outcome.

    xA, xB: [n_samples, d_model], row order matching events_log (scenario-major, turn-minor).
    events_log: per-row dicts from events.jsonl (as returned by utils.event_logger.load_events),
    each with at least 'scenario_id', 'turn_idx', 'event_type'.
    """
    n = xA.shape[0]
    if len(events_log) != n:
        raise ValueError(f"events_log length {len(events_log)} != activation rows {n}")

    turn_idx = np.array([e["turn_idx"] for e in events_log])
    scenario_id = np.array([e["scenario_id"] for e in events_log])
    event_type = np.array([e["event_type"] for e in events_log])
    n_turns = int(turn_idx.max()) + 1
    last_turn = n_turns - 1

    branch = branch_labels_from_events(events_log)
    branch_by_scenario = dict(zip(scenario_id.tolist(), branch.tolist()))

    # Global alignment fit once and applied to every row, so the frame is fixed across turns.
    xA_p, xB_p, delta, k = _global_pca_procrustes(xA, xB, pca_threshold)
    resid_norm = np.sum(delta**2, axis=1)  # per-sample ||delta_t||^2

    branches = sorted(set(branch.tolist()))
    result: Dict = dict(n_turns=n_turns, k=k, branches=branches, turns=list(range(n_turns)))

    for br in branches:
        pr_by_turn, n_by_turn, resid_mean, resid_std, dominant_event = [], [], [], [], []
        pr_ci_lo, pr_ci_hi = [], []
        for t in range(n_turns):
            mask = (turn_idx == t) & (branch == br)
            n_t = int(mask.sum())
            n_by_turn.append(n_t)
            if n_t >= 2:
                # Mean-center before the second moment: delta's cross-episode mean at a
                # given turn is dominated by systematic message-type/speaker-role content
                # (turn 1 is always the Follower's question, turn 2 the Director's answer,
                # etc.), not by spread across episodes. An uncentered second moment folds
                # that turn-level mean shift into "PR" as if it were concentration of
                # cross-episode divergence -- the same between-turn-mean confound
                # compute_turn_frame_coordination was written to avoid (module docstring
                # below), just previously left unfixed here. Empirically this mean term is
                # 70-95% of the uncentered second moment on the real gemma-2-2b-it run.
                d_t = delta[mask]
                d_t = d_t - d_t.mean(axis=0)
                Sigma = d_t.T @ d_t / n_t
                pr_by_turn.append(participation_ratio(Sigma))
            else:
                pr_by_turn.append(float("nan"))
            lo, hi = _bootstrap_pr_ci(delta[mask], n_boot=n_boot, seed=boot_seed)
            pr_ci_lo.append(lo)
            pr_ci_hi.append(hi)
            resid_mean.append(float(resid_norm[mask].mean()) if n_t else float("nan"))
            resid_std.append(float(resid_norm[mask].std()) if n_t else float("nan"))
            if n_t:
                types, counts = np.unique(event_type[mask], return_counts=True)
                dominant_event.append(str(types[np.argmax(counts)]))
            else:
                dominant_event.append(None)

        result[br] = dict(
            n=n_by_turn,
            PR=pr_by_turn,
            PR_ci_lo=pr_ci_lo,
            PR_ci_hi=pr_ci_hi,
            resid_norm_mean=resid_mean,
            resid_norm_std=resid_std,
            dominant_event=dominant_event,
        )

    # Per-scenario residual-norm trajectory, for overlaying individual sawtooth lines.
    per_scenario = {}
    for sid in sorted(set(scenario_id.tolist())):
        mask = scenario_id == sid
        order = np.argsort(turn_idx[mask])
        per_scenario[sid] = dict(
            resid_norm=resid_norm[mask][order].tolist(),
            event_type=event_type[mask][order].tolist(),
            branch=branch_by_scenario[sid],
        )
    result["per_scenario"] = per_scenario

    return result


def verify_h2_turns(traj: Dict) -> Dict:
    """H2 check adapted to the scripted 4-turn structure (see module docstring):

    contraction: PR should fall from the disagree turn (last_turn - 1, the 'resolve' turn's
    predecessor) to the resolve turn -- grounding absorbing variance during the grounded stretch.
    re-expansion: on the branch that ends in 'disagree' at the final turn, PR should rise again
    relative to the resolve turn (the sawtooth spike); on the branch that ends in 'agree', PR
    should keep falling or hold (grounding completes, no spike).

    Requires branches 'agree' and 'disagree' and n_turns >= 3 (resolve turn identified as the
    turn immediately before the final one, matching the mirror-task script).

    CAVEAT (kept as a secondary/shape diagnostic, not the primary H2 test -- see
    verify_h2_magnitude below): PR = (sum lambda)^2 / sum(lambda^2) is exactly scale-invariant,
    so it cannot detect a contraction that shrinks all divergent eigenvalues by a roughly common
    factor -- only a change in their *relative* proportions. Appendix A.5(i)'s PR-monotonicity
    proof is explicitly for "a single shrunk direction" (a Schur-concavity argument); the
    stronger, unconditional guarantee in the same proposition is that grounding is
    non-increasing in the Löwner order, which implies trace(Sigma) -- raw magnitude -- falls
    regardless of whether the contraction is uniform or single-direction. Verified on synthetic
    ground truth (exp_1_communicative_s5/validate_synthetic.py): a constructed 22x contraction
    in the divergent eigenvalues left PR at exactly 2.000, unchanged, while trace fell 22x. At
    r_div=1 (the real centered-analysis regime, Table 1) this is not a corner case: PR of a
    single eigenvalue is identically 1 always, so "concentration" isn't a meaningful quantity
    there at all -- magnitude is the only readout structurally capable of detecting grounding.
    """
    turns = traj["turns"]
    if len(turns) < 3 or "agree" not in traj["branches"] or "disagree" not in traj["branches"]:
        return dict(
            contraction_delta=float("nan"), agree_branch_delta=float("nan"),
            disagree_branch_delta=float("nan"), h2_supported=False,
            reason="insufficient turns or branches",
        )

    resolve_t, pre_resolve_t, final_t = turns[-2], turns[-3], turns[-1]
    _validate_resolve_schedule(traj, resolve_t, pre_resolve_t, final_t)
    # Each branch is a distinct subset of scenarios (fixed from turn 0 by which way they end
    # up resolving), so PR at shared early turns can differ by branch -- use each branch's own
    # resolve-turn value as the baseline for its own post-resolve transition.
    contraction_delta = traj["disagree"]["PR"][resolve_t] - traj["disagree"]["PR"][pre_resolve_t]
    agree_branch_delta = traj["agree"]["PR"][final_t] - traj["agree"]["PR"][resolve_t]        # expect <= 0
    disagree_branch_delta = traj["disagree"]["PR"][final_t] - traj["disagree"]["PR"][resolve_t]  # expect > 0

    return dict(
        contraction_delta=float(contraction_delta),
        agree_branch_delta=float(agree_branch_delta),
        disagree_branch_delta=float(disagree_branch_delta),
        h2_supported=bool(contraction_delta < 0 and disagree_branch_delta > 0 and agree_branch_delta <= disagree_branch_delta),
    )


def verify_h2_magnitude(traj: Dict, n_boot: int = 2000, seed: int = 0) -> Dict:
    """H2 check on raw residual magnitude (trace of the uncentered second moment, i.e.
    mean ||delta_t||^2) rather than PR -- see the caveat on verify_h2_turns for why: magnitude
    is what Appendix A.5(i)'s Löwner-order guarantee actually licenses unconditionally, while
    PR's guarantee only covers single-direction contraction and is provably blind to the
    uniform-contraction case (verified on synthetic ground truth).

    Same three-way sign test as verify_h2_turns (contraction into resolve; re-expansion on the
    disagree branch; hold-or-further-contract on the agree branch), but on
    traj['per_scenario'][sid]['resid_norm'] instead of the pooled per-turn PR, and with
    scenario-level bootstrap CIs on each delta (paired across the two turns being differenced,
    since each scenario contributes both -- the correct repeated-measures bootstrap for a paired
    contrast, matching the resampling unit used elsewhere for this dataset, e.g.
    compute_turn_frame_coordination).
    """
    turns = traj["turns"]
    if len(turns) < 3 or "agree" not in traj["branches"] or "disagree" not in traj["branches"]:
        return dict(
            contraction_delta=float("nan"), agree_branch_delta=float("nan"),
            disagree_branch_delta=float("nan"), h2_supported=False,
            reason="insufficient turns or branches",
        )

    resolve_t, pre_resolve_t, final_t = turns[-2], turns[-3], turns[-1]
    _validate_resolve_schedule(traj, resolve_t, pre_resolve_t, final_t)
    per_scenario = traj["per_scenario"]

    def _resid_by_turn(branch: str, t: int) -> Dict[str, float]:
        return {sid: v["resid_norm"][t] for sid, v in per_scenario.items() if v["branch"] == branch}

    def _paired_delta(branch: str, t_hi: int, t_lo: int) -> float:
        """mean(resid_norm at t_hi) - mean(resid_norm at t_lo) over that branch's scenarios."""
        hi, lo = _resid_by_turn(branch, t_hi), _resid_by_turn(branch, t_lo)
        return float(np.mean(list(hi.values())) - np.mean(list(lo.values())))

    contraction_delta = _paired_delta("disagree", resolve_t, pre_resolve_t)       # expect < 0
    agree_branch_delta = _paired_delta("agree", final_t, resolve_t)               # expect <= 0
    disagree_branch_delta = _paired_delta("disagree", final_t, resolve_t)         # expect > 0

    rng = np.random.default_rng(seed)

    def _boot_ci(branch: str, t_hi: int, t_lo: int) -> tuple:
        hi_map, lo_map = _resid_by_turn(branch, t_hi), _resid_by_turn(branch, t_lo)
        sids = np.array(sorted(hi_map))
        if len(sids) < 4:
            return float("nan"), float("nan")
        hi_vals = np.array([hi_map[s] for s in sids])
        lo_vals = np.array([lo_map[s] for s in sids])
        deltas = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(sids), size=len(sids))
            deltas.append(float(hi_vals[idx].mean() - lo_vals[idx].mean()))
        return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))

    contraction_ci = _boot_ci("disagree", resolve_t, pre_resolve_t)
    agree_branch_ci = _boot_ci("agree", final_t, resolve_t)
    disagree_branch_ci = _boot_ci("disagree", final_t, resolve_t)

    contraction_sig = contraction_ci[1] < 0        # CI entirely below 0
    disagree_branch_sig = disagree_branch_ci[0] > 0  # CI entirely above 0

    # The ordering check "agree_branch_delta <= disagree_branch_delta" on point estimates is a
    # weak test on its own -- two deltas can satisfy it while being statistically
    # indistinguishable. Bootstrap the DIFFERENCE directly (resampling each branch's scenarios
    # independently per replicate, since they're disjoint scenario sets) to test whether the
    # branches are actually differentiated, not just orderable.
    agree_hi, agree_lo = _resid_by_turn("agree", final_t), _resid_by_turn("agree", resolve_t)
    dis_hi, dis_lo = _resid_by_turn("disagree", final_t), _resid_by_turn("disagree", resolve_t)
    agree_sids_arr = np.array(sorted(agree_hi))
    dis_sids_arr = np.array(sorted(dis_hi))
    branch_diff_ci = (float("nan"), float("nan"))
    if len(agree_sids_arr) >= 4 and len(dis_sids_arr) >= 4:
        agree_hi_v = np.array([agree_hi[s] for s in agree_sids_arr])
        agree_lo_v = np.array([agree_lo[s] for s in agree_sids_arr])
        dis_hi_v = np.array([dis_hi[s] for s in dis_sids_arr])
        dis_lo_v = np.array([dis_lo[s] for s in dis_sids_arr])
        diffs = []
        for _ in range(n_boot):
            ia = rng.integers(0, len(agree_sids_arr), size=len(agree_sids_arr))
            idd = rng.integers(0, len(dis_sids_arr), size=len(dis_sids_arr))
            da = agree_hi_v[ia].mean() - agree_lo_v[ia].mean()
            dd = dis_hi_v[idd].mean() - dis_lo_v[idd].mean()
            diffs.append(dd - da)
        branch_diff_ci = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
    branch_diff_delta = disagree_branch_delta - agree_branch_delta
    branch_diff_significant = branch_diff_ci[0] > 0  # disagree's re-expansion exceeds agree's

    return dict(
        contraction_delta=contraction_delta,
        contraction_delta_ci=contraction_ci,
        contraction_significant=bool(contraction_sig),
        agree_branch_delta=agree_branch_delta,
        agree_branch_delta_ci=agree_branch_ci,
        disagree_branch_delta=disagree_branch_delta,
        disagree_branch_delta_ci=disagree_branch_ci,
        disagree_branch_significant=bool(disagree_branch_sig),
        branch_diff_delta=float(branch_diff_delta),
        branch_diff_delta_ci=branch_diff_ci,
        branch_diff_significant=bool(branch_diff_significant),
        h2_supported=bool(
            contraction_sig and disagree_branch_sig and agree_branch_delta <= disagree_branch_delta
        ),
        h2_branch_differentiated=bool(contraction_sig and branch_diff_significant),
    )


def plot_pr_trajectory(
    traj: Dict,
    out_path: str,
    n_example_scenarios: int = 12,
    seed: int = 0,
) -> None:
    """Two-panel sawtooth plot: pooled PR per turn, and per-scenario residual-norm trajectories."""
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    turns = traj["turns"]
    palette = {"agree": "seagreen", "disagree": "firebrick", "resolve": "steelblue"}
    default_labels = {
        "agree": "resolved by final turn (agree)",
        "disagree": "unresolved at final turn (disagree)",
    }

    # --- Panel 1: population PR per turn, split by outcome branch, with bootstrap 95% CI ---
    ax = axes[0]
    for br in traj["branches"]:
        pr = np.array(traj[br]["PR"])
        color = palette.get(br, "gray")
        lo = np.array(traj[br].get("PR_ci_lo", [np.nan] * len(pr)))
        hi = np.array(traj[br].get("PR_ci_hi", [np.nan] * len(pr)))
        # Clip to >= 0: an episode-resampled bootstrap CI can bracket outside the pooled point
        # estimate (different resampling unit), which matplotlib's errorbar rejects otherwise.
        yerr = np.vstack([pr - lo, hi - pr]).clip(min=0)
        ax.errorbar(turns, pr, yerr=yerr, marker="o", color=color, capsize=3,
                    label=f"{default_labels.get(br, br)}  (n={traj[br]['n'][0]})")
    ax.set_xticks(turns)
    ax.set_xlabel("Turn (communicative time)")
    ax.set_ylabel("Participation ratio (pooled across scenarios)")
    ax.set_title("H2: PR trajectory across interaction")
    ax.legend(fontsize=8)

    # --- Panel 2: per-scenario residual-norm sawtooth, sample of scenarios ---
    ax = axes[1]
    rng = np.random.default_rng(seed)
    per_scenario = traj["per_scenario"]
    n_branches = max(len(traj["branches"]), 1)
    for br in traj["branches"]:
        sids = [s for s, v in per_scenario.items() if v["branch"] == br]
        n_sample = min(n_example_scenarios // n_branches, len(sids))
        sample = rng.choice(sids, size=n_sample, replace=False) if n_sample else []
        color = palette.get(br, "gray")
        for sid in sample:
            ax.plot(turns, per_scenario[sid]["resid_norm"], color=color, alpha=0.35, linewidth=1)
    for br in traj["branches"]:
        color = palette.get(br, "gray")
        mean = np.array(traj[br]["resid_norm_mean"])
        std = np.array(traj[br]["resid_norm_std"])
        n_arr = np.array(traj[br]["n"], dtype=float)
        sem = std / np.sqrt(np.maximum(n_arr, 1))
        ax.fill_between(turns, mean - sem, mean + sem, color=color, alpha=0.15)
        ax.plot(turns, mean, color=color, linewidth=3, marker="o",
                label=default_labels.get(br, br))
    ax.set_xticks(turns)
    ax.set_xlabel("Turn (communicative time)")
    ax.set_ylabel(r"$\|\delta_t\|^2$  (per-step alignment residual)")
    ax.set_title("Per-scenario residual trajectories (mean ± SEM band)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"PR trajectory plot saved to {out_path}")


# ---------------------------------------------------------------------------
# Frame coordination: given F identified from the pooled fit, does the systematic (repeated-
# measures) turn-to-turn shift in mismatch live in F or in the divergent I/O complement?
# ---------------------------------------------------------------------------
#
# Second revision. The first version (an EVR-vs-null test on the whole retained k-dim subspace)
# conflated F with the divergent I/O block, which is supposed to vary by turn -- flagged every
# turn regardless of whether F itself was doing anything wrong. Scoping to F fixed that, but
# exposed a second, subtler problem: scenarios are the natural "subject" here (4 correlated
# turn-observations per scenario, repeated-measures design), and the null was built by pooling
# rows across *all* turns -- which mixes in the *between-turn mean* effect (turns differ
# systematically in content) into what was meant to be a within-turn chance baseline. That
# effect concentrates outside F (consistent with the residual-norm swings seen elsewhere), which
# deflates the pooled null and makes every turn look "unstable" by comparison regardless of
# whether anything is actually wrong -- the reverse of the first version's failure mode, same
# root cause (mixing a quantity that's supposed to vary by turn into a turn-agnostic reference).
#
# This version separates two genuinely different questions and gives each a valid reference:
#   - mean_shift_in_F_fraction (primary): treat "turn" as a repeated-measures factor. Compute
#     each turn's condition MEAN mismatch (across scenarios), then ask how much of the
#     across-turn variation in those means -- the between-conditions effect, not turn-level
#     noise -- projects onto F. H1 says F should stay put; H2 says I/O should carry the turn
#     dynamics; so this fraction is *expected* to be low. This is what's actually diagnostic.
#   - stability(t) (descriptive, within-turn): the across-scenario spread of delta at a single
#     turn that projects onto F. np.var already subtracts the turn-local mean, so this is a
#     legitimate within-turn quantity on its own -- it just isn't the interesting one, and is no
#     longer paired with a null built by pooling turns.
#   - occupancy(t) (descriptive, unchanged): how much of each agent's own turn-t activity (not
#     the mismatch) projects onto F -- naturally moves turn to turn, not an alarm.
#
# All three are read against a closed-form reference instead of a simulated null: a uniformly
# random r_F-dim subspace of the k-dim space captures exactly r_F/k of any fixed vector's
# squared norm in expectation. That reference doesn't depend on row grouping at all, so it has
# no repeated-measures confound to inherit.

def compute_turn_frame_coordination(
    xA: np.ndarray,
    xB: np.ndarray,
    events_log: List[Dict],
    F_hat: np.ndarray,
    pca_threshold: float = 0.95,
    n_boot: int = 200,
    seed: int = 0,
) -> Dict:
    """Repeated-measures-aware frame coordination, given F already identified from the pooled fit.

    F_hat: [k, r_F] orthonormal frame basis in the same k-dim PCA-projected space as xA_p/xB_p
    (e.g. utils.subspace_id.em_bootstrap's converged F_hat, called with the same pca_threshold
    and the same xA/xB -- centered or not -- used here, so the k-dim space lines up).
    """
    xA_p, xB_p, delta, k = _global_pca_procrustes(xA, xB, pca_threshold)
    if F_hat.shape[0] != k:
        raise ValueError(f"F_hat is in a {F_hat.shape[0]}-dim space but data project to k={k}; "
                          f"F_hat must come from em_bootstrap run on the same xA/xB and pca_threshold.")
    r_F = F_hat.shape[1]
    isotropic_reference = r_F / k

    turn_idx = np.array([e["turn_idx"] for e in events_log])
    scenario_id = np.array([e["scenario_id"] for e in events_log])
    n_turns = int(turn_idx.max()) + 1
    last_turn = n_turns - 1
    branch = branch_labels_from_events(events_log)
    branches = sorted(set(branch.tolist()))

    rng = np.random.default_rng(seed)

    def _frac_in_F(M: np.ndarray) -> float:
        """Fraction of M's (row-wise, mean-centered) variance captured by projecting onto F."""
        total = float(np.sum(np.var(M, axis=0)))
        if total <= 0:
            return float("nan")
        return float(np.sum(np.var(M @ F_hat, axis=0)) / total)

    def _mean_shift_fraction(delta_by_turn: List[np.ndarray]) -> float:
        """Fraction of the across-turn variance of condition means (the RM 'turn' effect) in F."""
        means = np.array([d.mean(axis=0) for d in delta_by_turn])  # [n_turns, k]
        dev = means - means.mean(axis=0)
        ss_total = float(np.sum(dev**2))
        if ss_total <= 0:
            return float("nan")
        return float(np.sum((dev @ F_hat) ** 2) / ss_total)

    result: Dict = dict(n_turns=n_turns, k=k, r_F=r_F, branches=branches, turns=list(range(n_turns)),
                         isotropic_reference=isotropic_reference)

    for br in branches:
        masks = [(turn_idx == t) & (branch == br) for t in range(n_turns)]
        n_by_turn = [int(m.sum()) for m in masks]

        stability = [_frac_in_F(delta[m]) if n_t >= 4 else float("nan")
                     for m, n_t in zip(masks, n_by_turn)]
        occ_A = [_frac_in_F(xA_p[m]) if n_t >= 4 else float("nan")
                 for m, n_t in zip(masks, n_by_turn)]
        occ_B = [_frac_in_F(xB_p[m]) if n_t >= 4 else float("nan")
                 for m, n_t in zip(masks, n_by_turn)]

        mean_shift_frac = _mean_shift_fraction([delta[m] for m in masks])

        # Scenario-level bootstrap CI for the mean-shift fraction: resample scenario *identity*
        # once per replicate and apply it consistently across all turns, preserving the
        # repeated-measures structure (same drawn scenarios contribute to every turn's mean).
        sid_to_row_by_turn = [{s: i for i, s in enumerate(scenario_id[m])} for m in masks]
        branch_scenarios = np.unique(scenario_id[branch == br])
        boot_vals = []
        for _ in range(n_boot):
            drawn = rng.choice(branch_scenarios, size=len(branch_scenarios), replace=True)
            delta_by_turn_boot = []
            for t in range(n_turns):
                lut = sid_to_row_by_turn[t]
                rows = [lut[s] for s in drawn if s in lut]
                delta_by_turn_boot.append(delta[masks[t]][rows])
            boot_vals.append(_mean_shift_fraction(delta_by_turn_boot))
        boot_vals = [v for v in boot_vals if not np.isnan(v)]
        ci_lo = float(np.percentile(boot_vals, 2.5)) if boot_vals else float("nan")
        ci_hi = float(np.percentile(boot_vals, 97.5)) if boot_vals else float("nan")

        result[br] = dict(
            n=n_by_turn,
            stability=stability,
            occupancy_A=occ_A,
            occupancy_B=occ_B,
            mean_shift_in_F_fraction=mean_shift_frac,
            mean_shift_in_F_ci_lo=ci_lo,
            mean_shift_in_F_ci_hi=ci_hi,
        )

    return result


def plot_frame_coordination(fc: Dict, out_path: str) -> None:
    """Two-panel plot: (1) the repeated-measures between-turn mean-shift-in-F fraction, the
    primary readout, and (2) descriptive within-turn stability and occupancy curves -- both
    read against the closed-form isotropic reference r_F/k rather than a simulated null."""
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    turns = fc["turns"]
    branches = fc["branches"]
    palette = {"agree": "seagreen", "disagree": "firebrick"}
    default_labels = {
        "agree": "resolved by final turn (agree)",
        "disagree": "unresolved at final turn (disagree)",
    }
    iso = fc["isotropic_reference"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # --- Panel 1: primary readout -- between-turn (repeated-measures) mean-shift-in-F ---
    ax = axes[0]
    vals = np.array([fc[br]["mean_shift_in_F_fraction"] for br in branches])
    lo = np.array([fc[br]["mean_shift_in_F_ci_lo"] for br in branches])
    hi = np.array([fc[br]["mean_shift_in_F_ci_hi"] for br in branches])
    colors = [palette.get(br, "gray") for br in branches]
    x = np.arange(len(branches))
    # Clip to >= 0: same bootstrap-CI-vs-point-estimate mismatch as plot_pr_trajectory above.
    yerr = np.vstack([vals - lo, hi - vals]).clip(min=0)
    ax.bar(x, vals, color=colors, alpha=0.8)
    ax.errorbar(x, vals, yerr=yerr, fmt="none", color="black", capsize=5)
    ax.axhline(iso, color="gray", linestyle=":", label=f"isotropic reference (r_F/k = {iso:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels([default_labels.get(br, br) for br in branches], rotation=10, ha="right")
    ax.set_ylabel("Fraction of between-turn mean shift inside F")
    ax.set_title("Repeated-measures view: does the systematic\nturn-to-turn shift live in F or in I/O?")
    ax.legend(fontsize=8)

    # --- Panel 2: descriptive within-turn stability and occupancy ---
    ax = axes[1]
    for br in branches:
        color = palette.get(br, "gray")
        ax.plot(turns, fc[br]["stability"], marker="o", color=color,
                label=f"stability, {default_labels.get(br, br)}")
        ax.plot(turns, fc[br]["occupancy_A"], marker="s", color=color, linestyle="--", alpha=0.5,
                label=f"occupancy A, {default_labels.get(br, br)}")
    ax.axhline(iso, color="gray", linestyle=":", label=f"isotropic reference (r_F/k = {iso:.2f})")
    ax.set_xticks(turns)
    ax.set_xlabel("Turn (communicative time)")
    ax.set_ylabel("Fraction inside F")
    ax.set_title("Descriptive: within-turn residual (stability) and\nown-activity (occupancy) -- see panel 1 for the test")
    ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Frame coordination plot saved to {out_path}")
