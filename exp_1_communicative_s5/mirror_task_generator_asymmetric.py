"""
Director-Follower synthetic dataset generator, privileged-ground variant.

mirror_task_generator.py's ambiguity lives entirely in the shared workspace:
two same-type items are visible to both agents, and "the <item>" is
underspecified regardless of which agent is asked. Both agents have
identical access to the disambiguating cue (color), so resolving it is
plain reference resolution — it never requires either agent to reason
about what the *other* agent can or cannot see, and so never exercises O
(each agent's model of the other's visibility).

This module instead builds ambiguity out of asymmetric access, matching
the structure of Keysar et al.'s privileged-ground paradigm: the shared
workspace has exactly one instance of the target-type item (unambiguous
on its own), and the Follower additionally has a same-type distractor in
their PRIVATE area, invisible to the Director. The Director's instruction
is fully determinate from the Director's own epistemic state (they know
of only one candidate); the ambiguity exists only for the Follower, and
only because the Follower must recognize that their private item is not
in common ground. Correct resolution requires modeling the partner's
visibility, not just enumerating visible items.

Maps to the F/I/O framework:
  F — shared workspace layout (single unambiguous shared instance)
  I — Director's knowledge of target; Follower's knowledge of own private item
  O — Follower's model of Director's (non-)visibility of the private item;
      Director's model of Follower's visibility
  G — grounding registry: which item the Follower has verified as the target

The sawtooth prediction (H2) is directly observable: the disagree turn opens
residual-PR divergence, resolve closes it, agree marks the stable low-PR state.

Intended to be run alongside mirror_task_generator.py (symmetric-ambiguity
control condition) rather than replacing it — H1 analysis can then contrast
F-only ambiguity (no O required) against privileged-ground ambiguity
(O required) on the same item/color vocabulary.

Unresolved-episode fraction (H2 branch requirement)
-----------------------------------------------------
A first pass at this dataset scripted every episode as fully resolving
(Director always confirms, Follower always ends up correct), which is what
the original mirror_task_generator.py does too. There, the exogenous
event-labeling in run_experiment.py (grading the model's own turn-by-turn
predictions against dialogue.gt_at_turn(), i.e. each DialogueTurn's own
speaker_knows/listener_knows -- see MultiTurnDialogue.gt_at_turn) still
produced a substantial "disagree" branch at the final turn (775/2000)
because gemma-2-2b-it occasionally got the meta-probe wrong even on a
fully-resolved script. This variant's turns 1-2 restate the resolution
reasoning more explicitly than the original's terse "I mean the X.", which
apparently pushed final-turn accuracy to 100% and eliminated that branch,
breaking utils/pr_trajectory.py's H2 test (it requires both "agree" and
"disagree" among the realized final-turn branches).

Rather than counting on incidental model error again, a `p_unresolved`
fraction of episodes are now genuinely unresolved by construction: the
Director's turn 2 fails to disambiguate (a non-committal deflection) and
the Follower's turn 3 explicitly guesses rather than confirms. Per-turn
ground truth (speaker_knows/listener_knows, which is what gt_at_turn feeds
to the exogenous event grader -- not the terminal gt_B_knows field) is set
to False throughout for these episodes, since the Follower never actually
comes to know the target. Whether the model's own predictions track this
correctly (producing "agree"/"resolve") or default to the resolved-episode
prior and answer wrong (producing "disagree") is still an empirical
question for the next probing run, but the ground-truth split itself no
longer depends on model luck the way the original's did.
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
class _DFSpecAsymmetric:
    shared_target: str          # the single item in the shared workspace — both agents see it
    follower_private: str       # same-type distractor, visible only to the Follower
    director_private: str       # unrelated item, visible only to the Director (no bearing on ambiguity)
    target: str                 # == shared_target; the only referent the Director could mean
    ambiguous_ref: str          # initial instruction; e.g. "the bin" — ambiguous only to the Follower
    goal_verb: str
    item_type: str
    resolved: bool              # False => Director's clarification fails; Follower never comes to know


def _df_spec(rng: random.Random, p_unresolved: float = 0.3875) -> _DFSpecAsymmetric:
    item_type = rng.choice(_ITEM_TYPES)
    colors = rng.sample(_COLORS, 4)
    # Single shared instance: unambiguous from the Director's perspective.
    shared_target = f"{colors[0]} {item_type}"
    # Same-type instance known only to the Follower — creates ambiguity that
    # exists solely on the Follower's side of the epistemic asymmetry.
    follower_private = f"{colors[1]} {item_type}"
    # Director's private item uses a different type so it never becomes a
    # candidate referent — it's asymmetric context, not a second ambiguity.
    other_type = rng.choice([t for t in _ITEM_TYPES if t != item_type])
    director_private = f"{colors[2]} {other_type}"
    return _DFSpecAsymmetric(
        shared_target=shared_target,
        follower_private=follower_private,
        director_private=director_private,
        target=shared_target,
        ambiguous_ref=f"the {item_type}",
        goal_verb=rng.choice(_GOAL_VERBS),
        item_type=item_type,
        resolved=(rng.random() >= p_unresolved),
    )


def generate_scenario(spec: _DFSpecAsymmetric, scenario_id: str, n_turns: int = 4) -> MultiTurnDialogue:
    """Single Director-Follower scenario with privileged-ground ambiguity.

    Turn 0 (null):     Director issues an instruction that is unambiguous
                        from their own (single-referent) perspective.
    Turn 1 (disagree):  Follower flags that THEY see two candidates — one
                        shared, one private — and asks the Director to
                        confirm which one the Director means, naming the
                        visibility asymmetry explicitly.
    Turn 2 (resolve, if spec.resolved):    Director confirms by reference to
                        their OWN visibility ("I can only see..."),
                        grounding the resolution in the asymmetric-access
                        fact rather than in a shared-space property.
    Turn 2 (disagree, if not spec.resolved): Director deflects instead of
                        disambiguating — the Follower's ambiguity is never
                        actually resolved.
    Turn 3 (agree, if spec.resolved):      Follower confirms — both agents'
                        representations aligned, including the Follower's
                        now-verified model of what the Director could see.
    Turn 3 (disagree, if not spec.resolved): Follower still doesn't know
                        which item is meant and says so, guessing rather
                        than confirming. Ground truth (speaker_knows /
                        listener_knows, which is what run_experiment.py's
                        gt_at_turn feeds to the exogenous event grader) is
                        False throughout — the Follower genuinely never
                        comes to know the target, regardless of how the
                        model's own predictions come out.

    All four grounding-event types are present in the resolved branch,
    satisfying C1/C2/C3 in aggregate across the dataset (the unresolved
    branch contributes no scripted agree/resolve turns of its own).
    """
    director, follower = "Director", "Follower"
    target = spec.target

    turns: List[DialogueTurn] = [
        DialogueTurn(
            turn_idx=0, speaker=director, listener=follower,
            message=f"Please {spec.goal_verb} {spec.ambiguous_ref}.",
            speaker_knows=True, listener_knows=False,
            expected_event_type="null",
        ),
        DialogueTurn(
            turn_idx=1, speaker=follower, listener=director,
            message=(
                f"I see two {spec.item_type}s: the {spec.shared_target} in our shared "
                f"workspace, and a {spec.follower_private} in my own area, which you "
                f"can't see. You must mean the shared one — can you confirm?"
            ),
            speaker_knows=False, listener_knows=True,
            expected_event_type="disagree",
        ),
    ]

    if spec.resolved:
        turns.append(DialogueTurn(
            turn_idx=2, speaker=director, listener=follower,
            message=(
                f"Correct — I can only see the {target} in the shared workspace, "
                f"so that's the one I mean."
            ),
            speaker_knows=True, listener_knows=True,
            expected_event_type="resolve",
        ))
        if n_turns >= 4:
            turns.append(DialogueTurn(
                turn_idx=3, speaker=follower, listener=director,
                message=f"Understood. I will {spec.goal_verb} the {target}.",
                speaker_knows=True, listener_knows=True,
                expected_event_type="agree",
            ))
    else:
        turns.append(DialogueTurn(
            turn_idx=2, speaker=director, listener=follower,
            message=(
                f"Honestly, either one is fine — just {spec.goal_verb} "
                f"whichever one you think is right."
            ),
            speaker_knows=True, listener_knows=False,
            expected_event_type="disagree",
        ))
        if n_turns >= 4:
            turns.append(DialogueTurn(
                turn_idx=3, speaker=follower, listener=director,
                message=(
                    f"I'm still not sure which {spec.item_type} you mean, but I'll "
                    f"go ahead and {spec.goal_verb} the one in the shared space."
                ),
                speaker_knows=False, listener_knows=True,
                expected_event_type="disagree",
            ))

    coop_goal = (
        f"Director and Follower must reach a shared representation of the target item "
        f"({target}) despite an instruction that is ambiguous only under the Follower's "
        f"privileged (non-common-ground) view, using perspective-taking about visibility."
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
        # True/False query compatible with the LLMProbe logit extractor.
        # gt_A_knows/gt_B_knows are terminal values; per-turn ground truth is
        # carried in DialogueTurn.speaker_knows / listener_knows and accessed
        # via MultiTurnDialogue.gt_at_turn() in run_experiment.py.
        query=f"Does the Follower know which specific item to {spec.goal_verb}? Answer True or False.",
        fact=f"The Follower should {spec.goal_verb} the {target}.",
        gt_A_knows=True,     # Director always knows their own intention
        gt_B_knows=(n_turns >= 4 and spec.resolved),  # unresolved: Follower never comes to know
        n_agents=2,
        agent_names=[director, follower],
        witnesses=[director],
        scenario_type="cooperative",
        cooperative_goal=coop_goal,
    )


def generate_dataset(
    output_jsonl: str,
    n_scenarios: int = 150,
    n_turns: int = 4,
    seed: int = 0,
    p_unresolved: float = 0.3875,
) -> int:
    """Generate a synthetic privileged-ground Director-Follower dataset.

    p_unresolved: fraction of episodes where the Director's clarification
    fails and the Follower never comes to know the target (see module
    docstring). Default 0.3875 matches the realized disagree-branch rate
    (775/2000) from the original symmetric-ambiguity dataset, so the two
    datasets stay comparable in final-turn branch balance for H2.

    All scenarios satisfy C1/C2/C3 in aggregate by construction.
    Returns number of dialogues written.
    """
    rng = random.Random(seed)
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    with open(out_path, "w") as fout:
        for i in range(n_scenarios):
            spec = _df_spec(rng, p_unresolved=p_unresolved)
            dialogue = generate_scenario(spec, scenario_id=f"dfa_{i:06d}", n_turns=n_turns)
            fout.write(json.dumps(dialogue.to_dict()) + "\n")
            n_written += 1

    return n_written
