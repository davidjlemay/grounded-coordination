"""Synthetic ground-truth data generator for validating the grounding estimator pipeline.

Generates paired activation-like samples x_t^A, x_t^B directly from the Appendix A.1 linear-
Gaussian factor model, with a KNOWN frame subspace and a KNOWN, analytically-predictable
Cov_episode[delta_t] trajectory (via utils.ensemble_operator, the ensemble/population reading
of the A.5 soft-update operator). Running the real estimator (utils.grounding_estimator,
utils.subspace_id, utils.pr_trajectory) on this data -- exactly as run_experiment.py/evaluate.py
do on real LLM activations -- checks whether the pipeline recovers a decomposition and a PR
trajectory we already know the right answer to, before trusting what it reports on data where
we don't.

Schedule (mirrors mirror_task_generator.py's 4-turn null -> disagree -> resolve ->
{agree|disagree} structure):
  turn 0 (null):      e_0 ~ N(0, Sigma0), no grounding event yet.
  turn 1 (disagree):  divergence is exposed/registered -- process-noise reinjection (Q1), not a
                       grounding update (A.2: disagreement REVEALS existing divergence, it
                       doesn't by itself resolve it).
  turn 2 (resolve):   grounding update (Kalman measurement toward the true state 0) applied
                       along both divergent directions with the SAME sigma^2 for every episode
                       (the population-homogeneity assumption utils.ensemble_operator documents).
  turn 3, branch='agree':    a further, more informative grounding update (confirmation).
  turn 3, branch='disagree': process-noise reinjection instead -- resolution failed to fully
                              close, mismatch re-expands (A.4 Remark 3's sawtooth source).

The frame block carries two components, matching what per-episode centering does and doesn't
remove (see utils.grounding_estimator.center_by_scenario docstring):
  - f_i: an episode-constant "content" value (stand-in for item/color/goal-verb identity) with
    large variance, dominating an uncentered/pooled PCA fit -- removed exactly by per-episode
    centering.
  - g(t): a population-level (identical across all episodes), turn-varying offset -- survives
    centering, and is what the "centered" analysis actually identifies as the frame in
    practice.
Both live in the same Q_F subspace so the estimator can't be expected to tell them apart from
geometry alone; they differ only in how they vary (within-episode-constant vs. cross-episode-
constant), which is exactly what centering exploits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from utils.ensemble_operator import kalman_measurement_update, reinject_sample, soft_update, reinject
from utils.grounding_estimator import participation_ratio


@dataclass
class SyntheticSpec:
    n_episodes: int = 2000
    r_F: int = 2
    r_I: int = 1
    r_O: int = 1
    n_noise_dims: int = 10
    seed: int = 0

    # Frame block
    content_var: float = 5.0       # per-episode-constant f_i variance (dominates pooled PCA)
    frame_pop_amplitude: float = 1.0  # scale of the population-level turn offset g(t)

    # Divergent block (shared across I and O directions for simplicity)
    sigma0_var: float = 1.0        # Var(e_0) per divergent dimension
    reinject_var_disagree_turn: float = 0.5   # Q1, turn-1 exposure reinjection
    sigma2_resolve: float = 0.05   # grounding informativeness at the resolve turn
    sigma2_confirm: float = 0.02   # grounding informativeness at the agree-branch final turn
    reinject_var_final_disagree: float = 0.4  # Q3, disagree-branch final-turn reinjection

    # Noise -- kept well below signal scale (frame ~1-4, divergent ~1-2) so PCA's 95%-variance
    # threshold has a real gap to find; see validate_synthetic.py's k recovery check.
    noise_dim_var: float = 0.003   # per-dimension variance of the ambient junk directions
    sigma_eps2: float = 0.01       # per-agent observation noise variance (isotropic)

    agree_branch_prob: float = 0.6125  # matches the real N=2000 run's realized split

    @property
    def k_true(self) -> int:
        return self.r_F + self.r_I + self.r_O

    @property
    def d(self) -> int:
        return self.k_true + self.n_noise_dims


@dataclass
class SyntheticDataset:
    xA: np.ndarray                 # [n_rows, d]
    xB: np.ndarray                 # [n_rows, d]
    events_log: List[Dict]         # one dict per row: scenario_id, turn_idx, event_type, branch
    scenario_ids: List[str]
    spec: SyntheticSpec
    Q: np.ndarray                  # [d, d] orthonormal basis; columns [0:r_F]=F, [r_F:r_F+r_I]=I,
                                    # [r_F+r_I:k_true]=O, [k_true:]=noise
    e_true: Dict[str, np.ndarray]  # branch -> [n_episodes_in_branch, n_turns, r_I+r_O] true divergent latents
    analytic_Sigma: Dict[str, List[np.ndarray]] = field(default_factory=dict)  # branch -> per-turn [k_true,k_true] predicted Cov_episode[delta_t] in Q-basis order
    analytic_PR: Dict[str, List[float]] = field(default_factory=dict)         # branch -> per-turn predicted PR of analytic_Sigma


def _divergent_schedule(spec: SyntheticSpec) -> Tuple[np.ndarray, List[dict]]:
    """Build the per-branch Kalman/reinjection schedule as a list of turn-transition ops.

    Each op is applied identically to every episode in the branch (population-homogeneous
    grounding), which is what makes the resulting Cov_episode[e_t] trajectory match
    utils.ensemble_operator's covariance recursion exactly.
    """
    r_div = spec.r_I + spec.r_O
    u_I = np.eye(r_div)[0] if spec.r_I > 0 else None
    u_O = np.eye(r_div)[spec.r_I] if spec.r_O > 0 else None
    Sigma0 = np.eye(r_div) * spec.sigma0_var
    Q1 = np.eye(r_div) * spec.reinject_var_disagree_turn
    Q3_dis = np.eye(r_div) * spec.reinject_var_final_disagree
    return Sigma0, dict(u_I=u_I, u_O=u_O, Q1=Q1, Q3_dis=Q3_dis)


def predict_analytic_trajectory(spec: SyntheticSpec) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, List[float]]]:
    """Closed-form Cov_episode[e_t] (r_div x r_div) and its PR at each turn, per branch, from
    utils.ensemble_operator alone -- no sampling. This is the ground-truth prediction the
    generated samples' empirical statistics, and the real estimator's output, are checked
    against."""
    Sigma0, sched = _divergent_schedule(spec)
    u_I, u_O, Q1, Q3_dis = sched["u_I"], sched["u_O"], sched["Q1"], sched["Q3_dis"]

    Sigma1 = reinject(Sigma0, Q1)
    Sigma2 = Sigma1
    if u_I is not None:
        Sigma2 = soft_update(Sigma2, u_I, spec.sigma2_resolve)
    if u_O is not None:
        Sigma2 = soft_update(Sigma2, u_O, spec.sigma2_resolve)

    Sigma3_agree = Sigma2
    if u_I is not None:
        Sigma3_agree = soft_update(Sigma3_agree, u_I, spec.sigma2_confirm)
    if u_O is not None:
        Sigma3_agree = soft_update(Sigma3_agree, u_O, spec.sigma2_confirm)
    Sigma3_disagree = reinject(Sigma2, Q3_dis)

    def _embed(Sigma_div: np.ndarray) -> np.ndarray:
        """Embed the r_div x r_div divergent covariance into the full k_true x k_true block-
        diagonal covariance in Q-basis order [F | I,O], adding the 2*sigma_eps2 measurement-
        noise floor every direction gets from independent per-agent observation noise."""
        k = spec.k_true
        S = np.eye(k) * (2 * spec.sigma_eps2)
        S[spec.r_F:, spec.r_F:] += Sigma_div
        return S

    Sigma_by_turn_agree = [_embed(Sigma0), _embed(Sigma1), _embed(Sigma2), _embed(Sigma3_agree)]
    Sigma_by_turn_disagree = [_embed(Sigma0), _embed(Sigma1), _embed(Sigma2), _embed(Sigma3_disagree)]

    analytic_Sigma = dict(agree=Sigma_by_turn_agree, disagree=Sigma_by_turn_disagree)
    analytic_PR = {
        br: [participation_ratio(S) for S in Sigmas] for br, Sigmas in analytic_Sigma.items()
    }
    return analytic_Sigma, analytic_PR


def generate(spec: Optional[SyntheticSpec] = None) -> SyntheticDataset:
    spec = spec or SyntheticSpec()
    rng = np.random.default_rng(spec.seed)

    d, k_true = spec.d, spec.k_true
    Q_full, _ = np.linalg.qr(rng.standard_normal((d, d)))
    Q = Q_full  # columns: [0:r_F]=F, [r_F:r_F+r_I]=I, [r_F+r_I:k_true]=O, [k_true:]=noise

    Sigma0, sched = _divergent_schedule(spec)
    u_I, u_O, Q1, Q3_dis = sched["u_I"], sched["u_O"], sched["Q1"], sched["Q3_dis"]
    Q1_chol = np.linalg.cholesky(Q1 + 1e-12 * np.eye(Q1.shape[0]))
    Q3_dis_chol = np.linalg.cholesky(Q3_dis + 1e-12 * np.eye(Q3_dis.shape[0]))

    n_turns = 4
    # Population-level turn offset g(t): fixed, shared by every episode; survives centering.
    g_t = rng.standard_normal((n_turns, spec.r_F)) * spec.frame_pop_amplitude

    n_agree = int(round(spec.n_episodes * spec.agree_branch_prob))
    branches = np.array(["agree"] * n_agree + ["disagree"] * (spec.n_episodes - n_agree))
    rng.shuffle(branches)

    xA_rows, xB_rows, events_log, scenario_ids = [], [], [], []
    e_true: Dict[str, List[np.ndarray]] = dict(agree=[], disagree=[])

    for i in range(spec.n_episodes):
        br = branches[i]
        sid = f"synth_{i:06d}"
        f_i = rng.standard_normal(spec.r_F) * np.sqrt(spec.content_var)  # episode-constant content

        # Sigma_cur tracks the actual running covariance through the schedule -- deterministic
        # and identical across episodes (population-homogeneity), matching
        # predict_analytic_trajectory's Sigma0->Sigma1->Sigma2->Sigma3 recursion exactly. Kalman
        # gains must be computed from this, not from the stale Sigma0, or the realized samples'
        # covariance trajectory silently diverges from the analytic prediction being validated
        # against.
        e0 = rng.multivariate_normal(np.zeros(Sigma0.shape[0]), Sigma0)
        Sigma_cur = reinject(Sigma0, Q1)
        e1 = reinject_sample(e0, Q1_chol, rng)

        e2 = e1.copy()
        if u_I is not None:
            e2, Sigma_cur = kalman_measurement_update(e2, Sigma_cur, u_I, spec.sigma2_resolve, rng)
        if u_O is not None:
            e2, Sigma_cur = kalman_measurement_update(e2, Sigma_cur, u_O, spec.sigma2_resolve, rng)

        if br == "agree":
            e3 = e2.copy()
            if u_I is not None:
                e3, Sigma_cur = kalman_measurement_update(e3, Sigma_cur, u_I, spec.sigma2_confirm, rng)
            if u_O is not None:
                e3, Sigma_cur = kalman_measurement_update(e3, Sigma_cur, u_O, spec.sigma2_confirm, rng)
        else:
            e3 = reinject_sample(e2, Q3_dis_chol, rng)

        e_traj = np.stack([e0, e1, e2, e3])  # [4, r_div]
        e_true[br].append(e_traj)

        for t, e_t in enumerate(e_traj):
            frame_val = g_t[t] + f_i  # [r_F]
            # A's row: own intention loads I-block, model-of-B loads O-block (see module docstring
            # in utils.ensemble_operator and appendix_A_formalization.md A.1 for the U_I/U_O split).
            # e_t = (a_t - a_hat_t, b_hat_t - b_t) directly IS the pre-noise residual on divergent
            # directions once we set x^A's I/O columns and x^B's I/O columns to the SAME Q columns
            # (Q_I loads a_t for A and a_hat_t for B; Q_O loads b_hat_t for A and b_t for B) --
            # this is the "same machinery under a perspective transformation" reading of A.1, and
            # it means R_true = I, so Procrustes should recover ~identity.
            zA = np.concatenate([frame_val, e_t])       # A's true signal in [F | I,O] coords
            zB = np.concatenate([frame_val, np.zeros_like(e_t)])  # B's signal: zero divergence (grounded reference)
            xA_signal = Q[:, :k_true] @ zA
            xB_signal = Q[:, :k_true] @ zB
            noise_A = Q[:, k_true:] @ (rng.standard_normal(spec.n_noise_dims) * np.sqrt(spec.noise_dim_var))
            noise_B = Q[:, k_true:] @ (rng.standard_normal(spec.n_noise_dims) * np.sqrt(spec.noise_dim_var))
            epsA = rng.standard_normal(d) * np.sqrt(spec.sigma_eps2)
            epsB = rng.standard_normal(d) * np.sqrt(spec.sigma_eps2)

            xA_rows.append(xA_signal + noise_A + epsA)
            xB_rows.append(xB_signal + noise_B + epsB)

            event_type = {0: "null", 1: "disagree", 2: "resolve", 3: br}[t]
            events_log.append(dict(scenario_id=sid, turn_idx=t, event_type=event_type, branch=br))
            scenario_ids.append(sid)

    analytic_Sigma, analytic_PR = predict_analytic_trajectory(spec)

    return SyntheticDataset(
        xA=np.array(xA_rows),
        xB=np.array(xB_rows),
        events_log=events_log,
        scenario_ids=scenario_ids,
        spec=spec,
        Q=Q,
        e_true={br: np.array(v) for br, v in e_true.items()},
        analytic_Sigma=analytic_Sigma,
        analytic_PR=analytic_PR,
    )
