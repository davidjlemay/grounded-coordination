"""
Multi-agent computational mechanics for S5/How_Many_Minds scenarios.

Models the communicative episode as an interactive HMM over binary belief states,
derives the mixed-state geometry (predicted F, I⊕O structure), and compares
against observed LLM activation geometry (H1 a priori prediction).

State space: For N agents and a single private event, each agent's belief state
is a posterior over {agent_i witnessed the event} for all i. The shared component
(F) = directions both agents update identically (public facts). The divergent
component (I⊕O) = who-knows-what (depends on private room assignments).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from pathlib import Path
import sys
_AA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_AA))
from gen import canonical_correlations  # noqa: E402


# ---------------------------------------------------------------------------
# Belief state
# ---------------------------------------------------------------------------

@dataclass
class S5BeliefState:
    """Probability distribution over possible worlds for N agents and a binary event."""
    n_agents: int
    worlds: np.ndarray          # [2^n_agents, n_agents] all possible witness assignments
    world_probs: np.ndarray     # [2^n_agents] current prior (uniform initially)
    agent_posteriors: Dict[str, np.ndarray] = field(default_factory=dict)
    # agent_name → [2^n_agents] posterior (conditioned on agent's observations)


def enumerate_worlds(n_agents: int) -> np.ndarray:
    """Return [2^n_agents, n_agents] array of all binary witness-assignment worlds."""
    return np.array(list(itertools.product([0, 1], repeat=n_agents)), dtype=np.float32)


def compute_agent_posterior(
    worlds: np.ndarray,
    world_probs: np.ndarray,
    obs_agent_idx: int,
    actual_witness: bool,
) -> np.ndarray:
    """Bayesian posterior for agent `obs_agent_idx` given it observed whether it witnessed.

    The agent observes its own witness status (actual_witness). Worlds inconsistent
    with this observation get probability 0; the rest are renormalized.
    """
    obs_val = float(actual_witness)
    mask = worlds[:, obs_agent_idx] == obs_val
    posterior = world_probs * mask.astype(np.float32)
    total = posterior.sum()
    return posterior / total if total > 1e-12 else posterior


def make_initial_state(
    n_agents: int,
    agent_names: List[str],
    witnesses: List[str],
) -> S5BeliefState:
    """Build the initial belief state from a How_Many_Minds scenario.

    Each agent knows only its own witness status; priors are uniform over
    all configurations consistent with own observation.
    """
    worlds = enumerate_worlds(n_agents)
    prior = np.ones(len(worlds), dtype=np.float32) / len(worlds)

    agent_posteriors: Dict[str, np.ndarray] = {}
    for i, name in enumerate(agent_names):
        is_witness = name in witnesses
        agent_posteriors[name] = compute_agent_posterior(worlds, prior, i, is_witness)

    return S5BeliefState(
        n_agents=n_agents,
        worlds=worlds,
        world_probs=prior,
        agent_posteriors=agent_posteriors,
    )


# ---------------------------------------------------------------------------
# Announcement operator (public update)
# ---------------------------------------------------------------------------

def apply_public_announcement(
    state: S5BeliefState,
    announced_agent_idx: int,
    announced_is_witness: bool,
) -> S5BeliefState:
    """Apply a public announcement: 'agent_i [did/did not] witness the event'.

    All agents who hear this announcement update their posteriors by eliminating
    worlds inconsistent with the announced fact. This is the epistemic update
    operator (hard public announcement, σ²→0 limit).
    """
    obs_val = float(announced_is_witness)
    mask = state.worlds[:, announced_agent_idx] == obs_val
    new_probs = state.world_probs * mask.astype(np.float32)
    total = new_probs.sum()
    if total < 1e-12:
        new_probs = state.world_probs.copy()
    else:
        new_probs = new_probs / total

    # Update all agent posteriors using the new shared prior
    new_posteriors: Dict[str, np.ndarray] = {}
    for i, name in enumerate(state.agent_posteriors):
        # Each agent uses its own private observation as a further condition
        # (their own witness status is already encoded in their starting posterior)
        # After a public announcement, each agent conditions on: their own obs AND the public fact
        posterior = new_probs.copy()  # posterior = prior after public update
        # The agent's own observation further conditions on its own witness status
        # (already encoded in the initial posterior; here we just apply the public mask)
        posterior = state.agent_posteriors[name] * mask.astype(np.float32)
        total_i = posterior.sum()
        new_posteriors[name] = posterior / total_i if total_i > 1e-12 else posterior

    return S5BeliefState(
        n_agents=state.n_agents,
        worlds=state.worlds,
        world_probs=new_probs,
        agent_posteriors=new_posteriors,
    )


def compute_belief_trajectory(
    n_agents: int,
    agent_names: List[str],
    witnesses: List[str],
    announcement_sequence: List[Tuple[int, bool]],
) -> List[S5BeliefState]:
    """Apply a sequence of public announcements and return per-step belief states.

    announcement_sequence: list of (agent_idx, is_witness) pairs, one per turn.
    Returns list of S5BeliefState objects (one per prefix, including initial state).
    """
    state = make_initial_state(n_agents, agent_names, witnesses)
    trajectory = [state]
    for agent_idx, is_witness in announcement_sequence:
        state = apply_public_announcement(state, agent_idx, is_witness)
        trajectory.append(state)
    return trajectory


# ---------------------------------------------------------------------------
# Computational mechanics: derive predicted frame geometry
# ---------------------------------------------------------------------------

def predict_frame_geometry(
    belief_trajectory: List[S5BeliefState],
    agent_names: List[str],
) -> Dict:
    """Derive the a priori predicted canonical angle spectrum for H1 comparison.

    For each consecutive pair of belief states, compute the belief-update direction
    vectors dP_A and dP_B (changes in agent posterior over worlds). Stack into
    matrices and compute canonical correlations to identify:
    - Shared directions (canonical corr ≈ 1) = predicted F (public facts)
    - Divergent directions (canonical corr < 1) = predicted I⊕O (private info)

    Returns dict with predicted_canonical_angles, predicted_r_F, predicted_r_diverge.
    """
    if len(belief_trajectory) < 2:
        return dict(predicted_canonical_angles=[], predicted_r_F=0, predicted_r_diverge=0)

    n_steps = len(belief_trajectory) - 1
    A_name, B_name = agent_names[0], agent_names[1]

    dA_list, dB_list = [], []
    for t in range(n_steps):
        prev, curr = belief_trajectory[t], belief_trajectory[t + 1]
        dA = curr.agent_posteriors[A_name] - prev.agent_posteriors[A_name]
        dB = curr.agent_posteriors[B_name] - prev.agent_posteriors[B_name]
        dA_list.append(dA)
        dB_list.append(dB)

    dA = np.array(dA_list)  # [n_steps, 2^n_agents]
    dB = np.array(dB_list)

    # Canonical correlations between A's and B's update directions
    # High corr = shared update direction (frame); low corr = private (I⊕O)
    corrs = canonical_correlations(dA, dB)

    # Frame = directions with corr above threshold 0.9
    threshold = 0.9
    r_F = int((corrs >= threshold).sum())
    r_diverge = len(corrs) - r_F

    return dict(
        predicted_canonical_angles=corrs.tolist(),
        predicted_r_F=r_F,
        predicted_r_diverge=r_diverge,
        dA=dA,
        dB=dB,
    )


def compare_to_observed(
    predicted: Dict,
    observed_canonical_corrs: np.ndarray,
) -> Dict:
    """Compare predicted vs. observed canonical angle spectra (H1 deviation metric).

    Aligns spectra by length, computes per-angle absolute difference.
    Returns max_error, mean_error, h1_deviation (mean over top-r_F components).
    """
    pred = np.array(predicted["predicted_canonical_angles"])
    obs = np.asarray(observed_canonical_corrs)

    # Trim to same length
    n = min(len(pred), len(obs))
    pred, obs = pred[:n], obs[:n]

    abs_diff = np.abs(pred - obs)
    r_F = predicted.get("predicted_r_F", max(1, n // 2))
    r_F = min(r_F, n)

    return dict(
        max_error=float(abs_diff.max()) if len(abs_diff) else float("nan"),
        mean_error=float(abs_diff.mean()) if len(abs_diff) else float("nan"),
        h1_deviation=float(abs_diff[:r_F].mean()) if r_F > 0 else float("nan"),
        n_components_compared=n,
    )


# ---------------------------------------------------------------------------
# Convenience: build announcement sequence from How_Many_Minds dialogue turns
# ---------------------------------------------------------------------------

def announcement_sequence_from_dialogue(
    dialogue_turns: List[Dict],
    agent_names: List[str],
) -> List[Tuple[int, bool]]:
    """Convert dialogue turns into (agent_idx, is_witness) announcement pairs.

    Each turn where a speaker reveals their witness status produces one announcement.
    Turns where the speaker does not reveal their status are skipped.

    dialogue_turns: list of dicts with keys 'speaker', 'speaker_knows' (bool).
    """
    name_to_idx = {name: i for i, name in enumerate(agent_names)}
    seq = []
    for turn in dialogue_turns:
        speaker = turn.get("speaker")
        speaker_knows = turn.get("speaker_knows")
        if speaker in name_to_idx and speaker_knows is not None:
            seq.append((name_to_idx[speaker], bool(speaker_knows)))
    return seq
