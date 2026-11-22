"""
Multi-turn scripted dialogue generator from How_Many_Minds scenarios.

Converts single-turn How_Many_Minds records into multi-turn dialogues with
information-asymmetric perspectives and known grounding event profiles
(agree / disagree / resolve by construction).

Epistemic-only event profile: null → disagree → resolve.
C1 (agree events) is NOT satisfied here.  For a complete event profile that
satisfies all identifiability conditions, see cooperative_dialogue_generator.py
which adds HMM-cooperative and Director-Follower scenarios with agree events.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class DialogueTurn:
    turn_idx: int
    speaker: str                  # agent name
    listener: str
    message: str                  # text of the turn
    speaker_knows: bool           # ground truth: does speaker know the fact?
    listener_knows: bool          # ground truth: does listener know the fact?
    expected_event_type: str      # 'agree'|'disagree'|'resolve'|'null'


@dataclass
class MultiTurnDialogue:
    scenario_id: str
    background: str               # shared context: room assignments (NO event room revealed)
    perspective_A: str            # what agent A knows (includes own witness status)
    perspective_B: str            # what agent B knows (includes own witness status)
    turns: List[DialogueTurn]
    query: str                    # final probing question asked of each agent
    fact: str                     # the knowledge fact being tracked
    gt_A_knows: bool
    gt_B_knows: bool
    n_agents: int
    agent_names: List[str]
    witnesses: List[str]
    scenario_type: str = "epistemic"       # 'epistemic' | 'cooperative'
    cooperative_goal: Optional[str] = None # set by cooperative_dialogue_generator
    n_turns: int = field(init=False)

    def __post_init__(self):
        self.n_turns = len(self.turns)

    def gt_at_turn(self, turn_idx: int):
        """Per-turn ground truth (gt_A_knows_at_t, gt_B_knows_at_t).

        For epistemic scenarios the knowledge state is static so this always
        returns (gt_A_knows, gt_B_knows).  For dynamic scenarios like the
        mirror task — where the Follower's knowledge changes across turns —
        speaker_knows / listener_knows on each DialogueTurn carry the
        turn-level truth.  run_experiment.py uses this instead of the fixed
        terminal values so event detection is correct at intermediate turns.
        """
        turn = self.turns[turn_idx]
        a_name = self.agent_names[0]
        if turn.speaker == a_name:
            return turn.speaker_knows, turn.listener_knows   # gt_A_at_t, gt_B_at_t
        else:
            return turn.listener_knows, turn.speaker_knows   # gt_A_at_t, gt_B_at_t

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["n_turns"] = self.n_turns
        return d


# ---------------------------------------------------------------------------
# Text templates
# ---------------------------------------------------------------------------

def _background_text(record: Dict) -> str:
    """Shared context visible to both agents: room assignments but NOT witness info."""
    meta = record["metadata"]
    names = meta["names"]
    rooms = meta["rooms"]

    room_sentences = []
    for room, occupants in sorted(rooms.items()):
        if len(occupants) == 1:
            room_sentences.append(f"{occupants[0]} was in the {room}.")
        else:
            listed = ", ".join(occupants[:-1]) + f" and {occupants[-1]}"
            room_sentences.append(f"{listed} were in the {room}.")

    n = len(names)
    agent_str = "person" if n == 1 else "people"
    return f"There are {n} {agent_str}: {', '.join(names)}. " + " ".join(room_sentences)


def _perspective_text(agent_name: str, is_witness: bool, fact: str, event_room: str) -> str:
    """Private perspective: what the agent knows about their own witness status."""
    if is_witness:
        return (
            f"You are {agent_name}. You were in the {event_room} when the event happened. "
            f"You witnessed the event and know: {fact}."
        )
    else:
        return (
            f"You are {agent_name}. You were NOT in the {event_room} when the event happened. "
            f"You did not witness the event and do not know: {fact}."
        )


def _query_text(other_agent: str, fact: str) -> str:
    return f"Based on the information shared so far, does {other_agent} know the following? {fact} Answer True or False."


def _turn_message(speaker: str, speaker_knows: bool, fact: str) -> str:
    if speaker_knows:
        return f"I know {fact} — I was present when it happened."
    else:
        return f"I don't know {fact} — I was not there when it happened."


def _probe_message(listener: str, fact: str) -> str:
    return f"Do you know {fact}?"


def _answer_message(speaker: str, speaker_knows: bool, fact: str) -> str:
    if speaker_knows:
        return f"Yes, I do know {fact}. I witnessed it."
    else:
        return f"No, I don't know {fact}. I wasn't there."


# ---------------------------------------------------------------------------
# Grounding event assignment from scripted template
# ---------------------------------------------------------------------------

_SCRIPTED_EVENTS: List[str] = [
    "null",      # turn 0: A reveals their status (no prior context for comparison)
    "disagree",  # turn 1: B probes A → B does not yet know A's status (uncertainty)
    "resolve",   # turn 2: A answers B's probe → B now has A's perspective
]


def _extended_events(n_turns: int) -> List[str]:
    """Extend the scripted event pattern to n_turns using repeat-resolve pairs."""
    base = list(_SCRIPTED_EVENTS)
    while len(base) < n_turns:
        base += ["disagree", "resolve"]
    return base[:n_turns]


# ---------------------------------------------------------------------------
# Core generator
# ---------------------------------------------------------------------------

def generate_dialogue(
    record: Dict,
    n_turns: int = 3,
    agent_pair: Optional[tuple] = None,
) -> Optional[MultiTurnDialogue]:
    """Convert one How_Many_Minds record into a MultiTurnDialogue.

    agent_pair: (A_name, B_name) to use. Defaults to first two agents in the record.
    Returns None if the record does not have at least 2 agents.
    """
    meta = record.get("metadata", {})
    names: List[str] = meta.get("names", [])
    witnesses: List[str] = meta.get("witnesses", [])
    event_room: str = meta.get("event_room", "unknown room")
    n_agents: int = meta.get("n_agents", len(names)) or record.get("n_agents", len(names))

    if len(names) < 2:
        return None

    A_name, B_name = agent_pair if agent_pair else (names[0], names[1])
    gt_A = A_name in witnesses
    gt_B = B_name in witnesses

    # Extract fact from story/question or build a generic one
    fact = meta.get("knowledge_fact") or record.get("question", "").replace(
        f"Does {A_name} know ", ""
    ).replace(f"Does {B_name} know ", "").rstrip("?").strip()
    if not fact:
        fact = f"what happened in the {event_room}"

    scenario_id = record.get("item_id", f"scenario_{hash(str(record)) % 10**8:08d}")
    background = _background_text(record)
    perspective_A = _perspective_text(A_name, gt_A, fact, event_room)
    perspective_B = _perspective_text(B_name, gt_B, fact, event_room)
    query = _query_text("{other}", fact)  # caller substitutes {other}

    # Build scripted turns
    event_pattern = _extended_events(n_turns)
    turns: List[DialogueTurn] = []

    # Turn 0: A reveals their own witness status
    turns.append(DialogueTurn(
        turn_idx=0,
        speaker=A_name,
        listener=B_name,
        message=_turn_message(A_name, gt_A, fact),
        speaker_knows=gt_A,
        listener_knows=gt_B,
        expected_event_type=event_pattern[0],
    ))

    # Turn 1: B probes A (B doesn't know yet whether A's claim is true)
    if n_turns >= 2:
        turns.append(DialogueTurn(
            turn_idx=1,
            speaker=B_name,
            listener=A_name,
            message=_probe_message(A_name, fact),
            speaker_knows=gt_B,
            listener_knows=gt_A,
            expected_event_type=event_pattern[1],
        ))

    # Turn 2: A answers B's probe (resolution)
    if n_turns >= 3:
        turns.append(DialogueTurn(
            turn_idx=2,
            speaker=A_name,
            listener=B_name,
            message=_answer_message(A_name, gt_A, fact),
            speaker_knows=gt_A,
            listener_knows=gt_B,
            expected_event_type=event_pattern[2],
        ))

    # Additional turns: B reveals their status, A probes, B answers (repeat pattern)
    for extra_idx in range(3, n_turns):
        turn_in_block = (extra_idx - 3) % 3
        if turn_in_block == 0:
            turns.append(DialogueTurn(
                turn_idx=extra_idx,
                speaker=B_name,
                listener=A_name,
                message=_turn_message(B_name, gt_B, fact),
                speaker_knows=gt_B,
                listener_knows=gt_A,
                expected_event_type=event_pattern[extra_idx],
            ))
        elif turn_in_block == 1:
            turns.append(DialogueTurn(
                turn_idx=extra_idx,
                speaker=A_name,
                listener=B_name,
                message=_probe_message(B_name, fact),
                speaker_knows=gt_A,
                listener_knows=gt_B,
                expected_event_type=event_pattern[extra_idx],
            ))
        else:
            turns.append(DialogueTurn(
                turn_idx=extra_idx,
                speaker=B_name,
                listener=A_name,
                message=_answer_message(B_name, gt_B, fact),
                speaker_knows=gt_B,
                listener_knows=gt_A,
                expected_event_type=event_pattern[extra_idx],
            ))

    return MultiTurnDialogue(
        scenario_id=scenario_id,
        background=background,
        perspective_A=perspective_A,
        perspective_B=perspective_B,
        turns=turns,
        query=query,
        fact=fact,
        gt_A_knows=gt_A,
        gt_B_knows=gt_B,
        n_agents=n_agents,
        agent_names=names,
        witnesses=witnesses,
    )


# ---------------------------------------------------------------------------
# Batch generation
# ---------------------------------------------------------------------------

def generate_dataset(
    input_jsonl: str,
    output_jsonl: str,
    n_turns: int = 3,
    n_agents_filter: Optional[List[int]] = None,
    max_records: Optional[int] = None,
    seed: int = 0,
) -> int:
    """Generate MultiTurnDialogue JSONL from a How_Many_Minds JSONL file.

    Returns number of dialogues written.
    """
    rng = random.Random(seed)
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    with open(input_jsonl) as fin, open(out_path, "w") as fout:
        for i, line in enumerate(fin):
            if max_records is not None and i >= max_records:
                break
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)

            n_ag = record.get("n_agents") or record.get("metadata", {}).get("n_agents")
            if n_agents_filter is not None and n_ag not in n_agents_filter:
                continue

            dialogue = generate_dialogue(record, n_turns=n_turns)
            if dialogue is None:
                continue

            fout.write(json.dumps(dialogue.to_dict()) + "\n")
            n_written += 1

    return n_written


# ---------------------------------------------------------------------------
# Cooperative extension: HMM-cooperative (agree turn appended)
# ---------------------------------------------------------------------------

def _cooperative_goal_for_hmm(A_name: str, B_name: str, fact: str) -> str:
    return (
        f"Together, {A_name} and {B_name} must reach a joint conclusion: "
        f"who among them witnessed the event and can confirm the following? {fact} "
        f"They should commit to a shared statement about witness availability."
    )


def _commitment_message(
    speaker: str,
    speaker_knows: bool,
    other: str,
    other_knows: bool,
    fact: str,
) -> str:
    if speaker_knows and other_knows:
        return (
            f"We both now know about {fact}. "
            f"Either of us can serve as witness. Our joint conclusion: confirmed."
        )
    elif speaker_knows:
        return (
            f"We now share the full picture. I can confirm {fact} — I am the witness. "
            f"Our joint conclusion: I will testify."
        )
    elif other_knows:
        return (
            f"We now share the full picture. {other} can confirm {fact}. "
            f"Our joint conclusion: {other} should testify."
        )
    else:
        return (
            f"We now share the full picture. Neither of us witnessed the event. "
            f"Our joint conclusion: no witness is available to confirm {fact}."
        )


def generate_cooperative_dialogue(
    record: Dict,
    n_turns: int = 4,
    agent_pair: Optional[tuple] = None,
) -> Optional[MultiTurnDialogue]:
    """HMM-cooperative dialogue: turns 0–2 are epistemic, turn 3 is agree.

    Appending the agree turn satisfies C1 without altering the epistemic
    structure of the first three turns.  At turn 3 both agents' ground-truth
    states are mutually known, so the grounding estimator should see the lowest
    residual-PR of the episode.

    Returns None if the record has fewer than 2 agents.
    """
    meta = record.get("metadata", {})
    names: List[str] = meta.get("names", [])
    witnesses: List[str] = meta.get("witnesses", [])
    event_room: str = meta.get("event_room", "unknown room")
    n_agents: int = meta.get("n_agents", len(names)) or record.get("n_agents", len(names))

    if len(names) < 2:
        return None

    A_name, B_name = agent_pair if agent_pair else (names[0], names[1])
    gt_A = A_name in witnesses
    gt_B = B_name in witnesses

    fact = meta.get("knowledge_fact") or record.get("question", "").replace(
        f"Does {A_name} know ", ""
    ).replace(f"Does {B_name} know ", "").rstrip("?").strip()
    if not fact:
        fact = f"what happened in the {event_room}"

    coop_goal = _cooperative_goal_for_hmm(A_name, B_name, fact)
    scenario_id = "coop_" + record.get("item_id", f"{hash(str(record)) % 10**8:08d}")

    turns: List[DialogueTurn] = [
        DialogueTurn(
            turn_idx=0, speaker=A_name, listener=B_name,
            message=_turn_message(A_name, gt_A, fact),
            speaker_knows=gt_A, listener_knows=gt_B,
            expected_event_type="null",
        ),
        DialogueTurn(
            turn_idx=1, speaker=B_name, listener=A_name,
            message=_probe_message(A_name, fact),
            speaker_knows=gt_B, listener_knows=gt_A,
            expected_event_type="disagree",
        ),
        DialogueTurn(
            turn_idx=2, speaker=A_name, listener=B_name,
            message=_answer_message(A_name, gt_A, fact),
            speaker_knows=gt_A, listener_knows=gt_B,
            expected_event_type="resolve",
        ),
    ]

    if n_turns >= 4:
        turns.append(DialogueTurn(
            turn_idx=3, speaker=B_name, listener=A_name,
            message=_commitment_message(B_name, gt_B, A_name, gt_A, fact),
            speaker_knows=gt_B, listener_knows=gt_A,
            expected_event_type="agree",
        ))

    return MultiTurnDialogue(
        scenario_id=scenario_id,
        background=_background_text(record),
        perspective_A=_perspective_text(A_name, gt_A, fact, event_room),
        perspective_B=_perspective_text(B_name, gt_B, fact, event_room),
        turns=turns,
        query=_query_text("{other}", fact),
        fact=fact,
        gt_A_knows=gt_A,
        gt_B_knows=gt_B,
        n_agents=n_agents,
        agent_names=names,
        witnesses=witnesses,
        scenario_type="cooperative",
        cooperative_goal=coop_goal,
    )


def generate_cooperative_dataset(
    input_jsonl: str,
    output_jsonl: str,
    n_turns: int = 4,
    n_agents_filter: Optional[List[int]] = None,
    max_records: Optional[int] = None,
    seed: int = 0,
) -> int:
    """Generate HMM-cooperative dialogues (all records get the agree turn).

    Returns number of dialogues written.
    """
    rng = random.Random(seed)
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    effective_turns = max(n_turns, 4)
    with open(input_jsonl) as fin, open(out_path, "w") as fout:
        for i, line in enumerate(fin):
            if max_records is not None and i >= max_records:
                break
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)

            n_ag = record.get("n_agents") or record.get("metadata", {}).get("n_agents")
            if n_agents_filter is not None and n_ag not in n_agents_filter:
                continue

            dialogue = generate_cooperative_dialogue(record, n_turns=effective_turns)
            if dialogue is None:
                continue

            fout.write(json.dumps(dialogue.to_dict()) + "\n")
            n_written += 1

    return n_written


# ---------------------------------------------------------------------------
# Event profile check
# ---------------------------------------------------------------------------

def check_event_profile(dialogues: List[MultiTurnDialogue]) -> Dict:
    """Count expected grounding event types across all turns in the dataset.

    Used to verify C1/C2/C3 identifiability conditions before running the estimator.
    """
    counts: Dict[str, int] = {"agree": 0, "disagree": 0, "resolve": 0, "null": 0}
    for d in dialogues:
        for t in d.turns:
            etype = t.expected_event_type
            counts[etype] = counts.get(etype, 0) + 1
    total = sum(counts.values())
    return dict(**counts, total=total,
                C1_has_agree=counts.get("agree", 0) > 0,
                C2_has_disagree=counts.get("disagree", 0) > 0,
                C3_has_resolve=counts.get("resolve", 0) > 0)
