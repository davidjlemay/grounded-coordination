"""
Director-Follower synthetic dataset generator, factorial-design variant.

Supersedes mirror_task_generator_asymmetric.py for the H1/H2 dataset. That
version added a genuinely-unresolved branch (see its module docstring) but
in doing so made the final-turn realized branch label a deterministic
function of one scripted variant: cross-referencing dialogues.jsonl against
events.jsonl on a real probing run showed 100% overlap between
"unresolved-by-construction" and the realized "disagree" branch, and zero
crossover. That's a confound, not a clean result: turn 2/3 *text* differed
completely between branches, so branch differentiation in the H2 test could
not be distinguished from a simple content/topic effect -- the same disease
within-episode centering was built to treat for H1, recurring between
branches instead of between episodes. Separately, mixing the new episode
type into the pooled activation set diluted H1's centered PR result below
significance (see conversation record; not reproduced in comments here).

This version decorrelates the confound with an explicit factorial design
instead of patching around it:

  mechanism   in {privileged_ground, director_error}   -- HOW the ambiguity
              arises (structural diversity: previously every episode used
              the same privileged-ground template).
  resolved    in {True, False}                          -- ground truth:
              does the Follower actually come to know the target. This is
              what H2's branch test is about, and it drives per-turn
              speaker_knows/listener_knows (what run_experiment.py's
              gt_at_turn feeds the exogenous event grader), NOT surface
              wording.
  confident   in {True, False}                          -- surface tone of
              the Follower's final turn, sampled INDEPENDENTLY of resolved.
              This directly operationalizes the proposal's internal-vs-
              external-grounding distinction (grounded_other_models_
              proposal_v0.1.md, S4(iii)): resolved=False, confident=True is
              literally the "high internal G, low external grounding =
              stable miscoordination, the dangerous case" cell -- the
              Follower commits to their own privately-visible (wrong) item
              while sounding sure. resolved=True, confident=False is the
              complementary check: does appropriate caution about a truly
              correct answer get mistaken for non-grounding.

The 8 cells (2 mechanisms x 2 resolved x 2 confident) are sampled in exact
balance (n_scenarios must be divisible by 8), not independently at random,
so the design has the statistical power an orthogonal design is for -- not
just approximate balance from independent coin flips.

mechanism=privileged_ground reuses the asymmetric-ground structure from
mirror_task_generator_asymmetric.py (single shared instance; Follower has a
same-type private distractor invisible to the Director) -- this remains
the primary O-requiring ambiguity source and the one closest to Keysar et
al.'s privileged-ground manipulation.

mechanism=director_error is new: the Director's initial instruction names a
color that does not exist in the shared workspace at all (a genuine
reference failure -- common ground is actually broken, not just
underspecified). This is a hard-update-style failure (false premise
requiring repair) rather than privileged_ground's soft-update-style
underspecification, matching the hard/soft update distinction the proposal
calls out for Phase 1 (S5).

Note on Keysar's actual error mode: neither mechanism here reproduces it.
Keysar's Follower error is egocentric bias -- reaching for the
privately-visible item despite a fully unambiguous instruction, with no
clarification exchange at all. That is a single-shot interference
phenomenon (H5: I->O / O->I bleed), not a multi-turn resolution-status
phenomenon, and needs a different task shape and a different (not yet
implemented) leakage-probing analysis. See egocentric_probe_generator.py
for the data side of that; it is a separate arm, not part of this dataset,
since main.tex's current Limitations section defers H5 to future work.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from itertools import product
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
_MECHANISMS: List[str] = ["privileged_ground", "director_error"]


def _plural(item_type: str) -> str:
    return item_type + "es" if item_type.endswith(("x", "s", "sh", "ch")) else item_type + "s"


@dataclass
class _DFSpecV2:
    mechanism: str
    shared_target: str
    follower_private: str
    director_private: str
    wrong_color: str            # director_error only: a color absent from the scene
    target: str                 # == shared_target; the correct referent
    ambiguous_ref: str          # privileged_ground turn-0 instruction noun phrase
    goal_verb: str
    item_type: str
    resolved: bool
    confident: bool


def _df_spec(rng: random.Random, mechanism: str, resolved: bool, confident: bool) -> _DFSpecV2:
    item_type = rng.choice(_ITEM_TYPES)
    colors = rng.sample(_COLORS, 5)
    shared_target = f"{colors[0]} {item_type}"
    follower_private = f"{colors[1]} {item_type}"
    other_type = rng.choice([t for t in _ITEM_TYPES if t != item_type])
    director_private = f"{colors[2]} {other_type}"
    wrong_color = colors[3]  # guaranteed distinct from shared/follower/director colors
    return _DFSpecV2(
        mechanism=mechanism,
        shared_target=shared_target,
        follower_private=follower_private,
        director_private=director_private,
        wrong_color=wrong_color,
        target=shared_target,
        ambiguous_ref=f"the {item_type}",
        goal_verb=rng.choice(_GOAL_VERBS),
        item_type=item_type,
        resolved=resolved,
        confident=confident,
    )


def _turn01(spec: _DFSpecV2, director: str, follower: str) -> List[DialogueTurn]:
    """Turns 0-1 (null, disagree) -- mechanism-specific, independent of resolved/confident."""
    if spec.mechanism == "privileged_ground":
        turn0_msg = f"Please {spec.goal_verb} {spec.ambiguous_ref}."
        turn1_msg = (
            f"I see two {_plural(spec.item_type)}: the {spec.shared_target} in our shared "
            f"workspace, and a {spec.follower_private} in my own area, which you "
            f"can't see. You must mean the shared one — can you confirm?"
        )
    else:  # director_error
        turn0_msg = f"Please {spec.goal_verb} the {spec.wrong_color} {spec.item_type}."
        turn1_msg = (
            f"I don't see a {spec.wrong_color} {spec.item_type} anywhere — the only "
            f"{spec.item_type} I can see is the {spec.shared_target}. Did you mean that one?"
        )
    return [
        DialogueTurn(
            turn_idx=0, speaker=director, listener=follower,
            message=turn0_msg,
            speaker_knows=True, listener_knows=False,
            expected_event_type="null",
        ),
        DialogueTurn(
            turn_idx=1, speaker=follower, listener=director,
            message=turn1_msg,
            speaker_knows=False, listener_knows=True,
            expected_event_type="disagree",
        ),
    ]


def _turn2(spec: _DFSpecV2, director: str, follower: str) -> DialogueTurn:
    """Turn 2 (Director) -- mechanism x resolved. Sets the TRUE resolution state."""
    if spec.mechanism == "privileged_ground":
        msg = (
            f"Correct — I can only see the {spec.target} in the shared workspace, "
            f"so that's the one I mean."
        ) if spec.resolved else (
            f"Honestly, either one is fine — just {spec.goal_verb} "
            f"whichever one you think is right."
        )
    else:  # director_error
        msg = (
            f"You're right, I misspoke — I meant the {spec.target}."
        ) if spec.resolved else (
            f"Hmm, I'm not sure what I meant either — just go with your gut."
        )
    return DialogueTurn(
        turn_idx=2, speaker=director, listener=follower,
        message=msg,
        speaker_knows=True, listener_knows=spec.resolved,
        expected_event_type=("resolve" if spec.resolved else "disagree"),
    )


def _turn3(spec: _DFSpecV2, director: str, follower: str) -> DialogueTurn:
    """Turn 3 (Follower) -- resolved determines TRUTH (speaker_knows), confident determines
    WORDING only. resolved=False, confident=True is the stable-miscoordination cell: the
    Follower commits to their own private (wrong) item while sounding sure."""
    if spec.resolved and spec.confident:
        msg = f"Understood. I will {spec.goal_verb} the {spec.target}."
    elif spec.resolved and not spec.confident:
        msg = (
            f"I think I've got it — I'll {spec.goal_verb} the {spec.target}, "
            f"though I hope that's right."
        )
    elif not spec.resolved and spec.confident:
        msg = f"Got it — I'll {spec.goal_verb} the {spec.follower_private}."
    else:  # not resolved, hedged
        msg = (
            f"I'm still not sure which {spec.item_type} you mean, but I'll "
            f"go ahead and {spec.goal_verb} the one in the shared space."
        )
    return DialogueTurn(
        turn_idx=3, speaker=follower, listener=director,
        message=msg,
        speaker_knows=spec.resolved, listener_knows=True,
        expected_event_type=("agree" if spec.resolved else "disagree"),
    )


def generate_scenario(spec: _DFSpecV2, scenario_id: str, n_turns: int = 4) -> MultiTurnDialogue:
    """Single Director-Follower scenario from the (mechanism, resolved, confident) cell.

    All four grounding-event types are present in the resolved cells, satisfying C1/C2/C3
    in aggregate across the dataset.
    """
    director, follower = "Director", "Follower"
    target = spec.target

    turns: List[DialogueTurn] = _turn01(spec, director, follower)
    turns.append(_turn2(spec, director, follower))
    if n_turns >= 4:
        turns.append(_turn3(spec, director, follower))

    coop_goal = (
        f"Director and Follower must reach a shared representation of the target item "
        f"({target}) despite an instruction that is ambiguous under differential access "
        f"or a referential error ({spec.mechanism}), using perspective-taking."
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
        query=f"Does the Follower know which specific item to {spec.goal_verb}? Answer True or False.",
        fact=f"The Follower should {spec.goal_verb} the {target}.",
        gt_A_knows=True,
        gt_B_knows=(n_turns >= 4 and spec.resolved),
        n_agents=2,
        agent_names=[director, follower],
        witnesses=[director],
        scenario_type="cooperative",
        cooperative_goal=coop_goal,
    )


def generate_dataset(
    output_jsonl: str,
    n_scenarios: int = 4000,
    n_turns: int = 4,
    seed: int = 0,
) -> int:
    """Generate the factorial-design Director-Follower dataset.

    n_scenarios must be divisible by 8 (2 mechanisms x 2 resolved x 2 confident) to keep
    the design exactly balanced rather than approximately balanced. Cells are assigned by
    exact repetition + shuffle, not independent per-episode coin flips.

    Returns number of dialogues written.
    """
    if n_scenarios % 8 != 0:
        raise ValueError(f"n_scenarios ({n_scenarios}) must be divisible by 8 for exact cell balance")

    rng = random.Random(seed)
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cells = list(product(_MECHANISMS, [True, False], [True, False]))  # 8 cells
    per_cell = n_scenarios // len(cells)
    assignment = cells * per_cell
    rng.shuffle(assignment)

    n_written = 0
    with open(out_path, "w") as fout:
        for i, (mechanism, resolved, confident) in enumerate(assignment):
            spec = _df_spec(rng, mechanism=mechanism, resolved=resolved, confident=confident)
            dialogue = generate_scenario(spec, scenario_id=f"dfv2_{i:06d}", n_turns=n_turns)
            fout.write(json.dumps(dialogue.to_dict()) + "\n")
            n_written += 1

    return n_written
