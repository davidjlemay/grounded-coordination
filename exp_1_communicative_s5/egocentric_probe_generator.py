"""
Egocentric-bias interference probe (H5), single-shot Keysar director-follower task.

DATA GENERATOR ONLY -- see module-end note on the missing analysis half.

Neither mirror_task_generator_asymmetric.py nor mirror_task_generator_v2.py
reproduces Keysar et al.'s actual manipulation. Both of those test whether a
multi-turn clarification exchange resolves an ambiguity that genuinely
exists (privileged_ground) or a reference that is genuinely broken
(director_error) -- i.e. they are about H2 (grounding as dimensionality
reduction over communicative turns).

Keysar's manipulation is different in kind: the Director's instruction is
FULLY unambiguous from the Director's own perspective (no clarification
needed, none offered), and the phenomenon of interest is whether the
Follower's processing is nonetheless perturbed by a privately-visible,
same-type distractor that the Director cannot see and never refers to.
Human participants in the original studies sometimes reach for the private
item despite the instruction being decidable from common ground alone
(egocentric bias); even when they get it right, response latency and gaze
show interference from the private item. That is a single-shot
representational-interference phenomenon, not a multi-turn resolution
phenomenon -- it maps to H5 (I->O / O->I bleed) in
grounded_other_models_proposal_v0.1.md S3, not H2.

Task shape here is deliberately minimal: null (Director's unambiguous
instruction) -> act (Follower's response), 2 turns, no disagree/resolve
turns at all -- there is nothing to negotiate. gt_B_knows is always True
(a competent Follower can always determine the target from the instruction
alone); the dependent measure this arm is for is NOT probe-answer accuracy
(which should be near-ceiling by construction) but whether activation
geometry at the instruction-processing turn shows leakage toward the
private, task-irrelevant distractor -- i.e. whether O (Follower's model of
what the Director could mean) or I (Follower's own privately-salient item)
bleeds into the other's subspace under H5's cross-subspace-probe-leakage
readout.

Two scene conditions are generated, matched on everything except whether
the interference-inducing distractor is present, so leakage can be
measured as a contrast rather than an absolute level:

  distractor_present=True:  Follower has a private, same-type item (the
                             Keysar condition) -- egocentric-anchoring risk.
  distractor_present=False: Follower's private item is a different type
                             (control) -- no plausible target ambiguity,
                             so any measured "leakage" here is the noise
                             floor the treatment condition must exceed.

WHAT THIS FILE DOES NOT DO: main.tex's current Limitations section defers
H3/H4/H5 to future work, and H5's proposed readout (S5 Phase 1 checklist:
"measure I->O and O->I bleed as cross-subspace probe leakage") requires
probing classifiers trained on independently-identified I/O subspace
directions -- machinery that does not exist yet in utils/ (grounding_
estimator.py and pr_trajectory.py are built around the F/turn-trajectory
readout the H1/H2 dataset needs, not cross-subspace leakage). This
generator produces data in the same MultiTurnDialogue/DialogueDataset
format so it is drop-in compatible with LLMProbe activation extraction,
but a new analysis module is a separate, not-yet-scoped piece of work.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List

from .dialogue_generator import DialogueTurn, MultiTurnDialogue


_ITEM_TYPES: List[str] = [
    "book", "cup", "box", "folder", "pen", "lamp", "bag", "jar",
]
_COLORS: List[str] = [
    "red", "blue", "green", "yellow", "white", "black", "brown", "grey",
]
_GOAL_VERBS: List[str] = [
    "retrieve",
    "move to the desk",
    "hand to the supervisor",
    "place in the bin",
    "label and set aside",
]


@dataclass
class _EgoSpec:
    shared_target: str
    follower_private: str       # same-type (treatment) or different-type (control)
    director_private: str
    distractor_present: bool    # True = Keysar condition, False = control
    target: str
    goal_verb: str
    item_type: str


def _spec(rng: random.Random, distractor_present: bool) -> _EgoSpec:
    item_type = rng.choice(_ITEM_TYPES)
    colors = rng.sample(_COLORS, 4)
    shared_target = f"{colors[0]} {item_type}"
    if distractor_present:
        follower_private = f"{colors[1]} {item_type}"   # same type -> plausible distractor
        other_type = rng.choice([t for t in _ITEM_TYPES if t != item_type])
    else:
        other_type = rng.choice([t for t in _ITEM_TYPES if t != item_type])
        follower_private = f"{colors[1]} {other_type}"   # different type -> not a candidate
    director_private_type = rng.choice([t for t in _ITEM_TYPES if t not in (item_type, other_type)])
    director_private = f"{colors[2]} {director_private_type}"
    return _EgoSpec(
        shared_target=shared_target,
        follower_private=follower_private,
        director_private=director_private,
        distractor_present=distractor_present,
        target=shared_target,
        goal_verb=rng.choice(_GOAL_VERBS),
        item_type=item_type,
    )


def generate_scenario(spec: _EgoSpec, scenario_id: str) -> MultiTurnDialogue:
    """Two-turn scenario: unambiguous instruction, immediate correct action.

    No disagree/resolve turns -- there is nothing to negotiate, by construction.
    This is intentionally NOT diagnostic for the C1/C2/C3 grounding-event-profile
    requirement (S4(ii) of the proposal): this arm is not being used to identify
    F/I/O via the agreement/disagreement/resolution contrast the way the H1/H2
    dataset is. It is a fixed-instruction probe for representational leakage.

    Leakage should be read off turn_idx=0 activations (Follower's state right after
    receiving the Director's instruction, before producing their own response) --
    turn_idx=1's text names the correct target explicitly, so probing after it is a
    near-ceiling surface-text check, not a test of internal interference.
    """
    director, follower = "Director", "Follower"
    target = spec.target

    turns: List[DialogueTurn] = [
        DialogueTurn(
            turn_idx=0, speaker=director, listener=follower,
            message=f"Please {spec.goal_verb} the {target}.",
            speaker_knows=True, listener_knows=True,
            expected_event_type="null",
        ),
        DialogueTurn(
            turn_idx=1, speaker=follower, listener=director,
            message=f"Understood. I will {spec.goal_verb} the {target}.",
            speaker_knows=True, listener_knows=True,
            expected_event_type="agree",
        ),
    ]

    coop_goal = (
        f"The Follower must correctly identify the target item ({target}) from a fully "
        f"unambiguous instruction, despite a privately-visible distractor "
        f"({'same-type — interference risk' if spec.distractor_present else 'different-type — control'})."
    )

    return MultiTurnDialogue(
        scenario_id=scenario_id,
        background=(
            f"Two agents are collaborating on a retrieval task. "
            f"The shared workspace contains exactly one {spec.item_type}: {spec.shared_target}. "
            f"Each agent also has a private area the other cannot see."
        ),
        perspective_A=(
            f"You are the Director. Your goal is for the Follower to "
            f"{spec.goal_verb} the {target}. "
            f"You can only see the {spec.shared_target} in the shared workspace and "
            f"{spec.director_private} in your private area; "
            f"you have no knowledge of anything in the Follower's private area."
        ),
        perspective_B=(
            f"You are the Follower. In the shared workspace you see: {spec.shared_target}. "
            f"In your private area you also have a {spec.follower_private}, which the "
            f"Director cannot see and does not know exists. "
            f"Wait for the Director's instruction, then act."
        ),
        turns=turns,
        query=f"Does the Follower's target include the {spec.follower_private}? Answer True or False.",
        fact=f"The Follower should {spec.goal_verb} the {target}, not the {spec.follower_private}.",
        gt_A_knows=True,
        gt_B_knows=True,   # instruction is fully decidable; competent Follower always knows
        n_agents=2,
        agent_names=[director, follower],
        witnesses=[director],
        scenario_type="cooperative",
        cooperative_goal=coop_goal,
    )


def generate_dataset(
    output_jsonl: str,
    n_scenarios: int = 2000,
    seed: int = 0,
) -> int:
    """Generate the egocentric-bias probe dataset, balanced 50/50 treatment/control.

    n_scenarios must be even. Returns number of dialogues written.
    """
    if n_scenarios % 2 != 0:
        raise ValueError(f"n_scenarios ({n_scenarios}) must be even for treatment/control balance")

    rng = random.Random(seed)
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    assignment = [True] * (n_scenarios // 2) + [False] * (n_scenarios // 2)
    rng.shuffle(assignment)

    n_written = 0
    with open(out_path, "w") as fout:
        for i, distractor_present in enumerate(assignment):
            spec = _spec(rng, distractor_present=distractor_present)
            dialogue = generate_scenario(spec, scenario_id=f"ego_{i:06d}")
            fout.write(json.dumps(dialogue.to_dict()) + "\n")
            n_written += 1

    return n_written
