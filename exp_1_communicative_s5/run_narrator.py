"""
WP-F (narrator baseline, G1): hidden-state extraction for a third role N (Narrator).

The Narrator reads the same dialogue transcript as the Director (A) and Follower (B), from the
outside: it sees the shared background and what the two agents say to each other, but neither
agent's private area. It is asked the same query. Comparing D-F alignment against D-N and F-N
alignment separates "two perspectives share a frame" from "the same model reading the same text"
(see docs/iclr2027/REBUTTAL_EXPERIMENT_PLAN.md, WP-F).

How N is injected without editing llm_probe.py / run_experiment.py:
  * `NarratorProbe` subclasses `LLMProbe` and overrides only `probe_dialogue`. For roles "A" and
    "B" it defers to `LLMProbe.probe_dialogue` unchanged, so their prompts, batching (one batch
    of n_turns prompts per (dialogue, role)), positions, layers, dtype and True/False logit
    extraction are byte-identical to run_experiment.py. For role "N" it builds the prompts with
    `build_narrator_prompt_parts` and sends them through the inherited `probe_turn_batch`, so
    everything downstream of the prompt string is the same code path as A/B.
  * The narrator context reuses `llm_probe._build_context_prefix(dialogue, "A", t)` and swaps
    only the perspective paragraph, so the transcript block ("Conversation so far:" + one
    "Speaker: message" line per previous turn) is produced by the same function A/B use.

Outputs (in --output_dir; layout mirrors run_experiment.py):
  x{R}_last.npy                    answer position, true final layer, one row per (episode, turn)
  x{R}_{position}_L{layer}.npy     every other captured (position, layer)
  narrator_events.jsonl            one row per (episode, turn), scenario-major / turn-minor, with
                                   per-role prediction, logits, p_true and correctness
  narrator_results.json            config, activation file index, prediction accuracy, meta
  narrator_prompt_example.txt      the full narrator prompt for episode 0, turn 2 (if present)

Usage (from AgentAlignment/):
    HF_HUB_OFFLINE=1 python -m exp_1_communicative_s5.run_narrator \\
        --model_id Qwen/Qwen2.5-0.5B-Instruct \\
        --input_jsonl exp_1_communicative_s5/data/mirror_task_dialogues_asymmetric_n2000.jsonl \\
        --output_dir results/narrator_smoke --n_scenarios 10 --roles A B N \\
        --probe_layers -1 -6 -12 -18 --probe_positions answer context_end --dtype fp32
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from .dialogue_generator import MultiTurnDialogue, check_event_profile
from .llm_probe import LLMProbe, _build_context_prefix, _build_probe_prompt_parts
from .run_experiment import _activation_filename, _load_or_generate_dialogues, _parse_layers


NARRATOR_PERSPECTIVE = (
    "You are an observer reading a conversation between a Director and a Follower. "
    "You see only what they say to each other; you cannot see either agent's private area."
)

ROLES = ("A", "B", "N")


# ---------------------------------------------------------------------------
# Narrator prompt
# ---------------------------------------------------------------------------

def build_narrator_context(dialogue: MultiTurnDialogue, up_to_turn: int) -> str:
    """Background, blank line, narrator perspective, blank line, then the transcript block exactly
    as roles A/B get it. Derived from _build_context_prefix's own output for role A (whose layout
    is "background\\n\\nperspective_A\\n\\n<transcript block>") by swapping only the perspective,
    so the transcript formatting can't drift from what A/B see."""
    ctx_A = _build_context_prefix(dialogue, "A", up_to_turn)
    head_A = "\n".join([dialogue.background, "", dialogue.perspective_A, ""])
    if not ctx_A.startswith(head_A):
        raise AssertionError("llm_probe._build_context_prefix layout changed; narrator prompt "
                             "can no longer be derived from it safely")
    transcript = ctx_A[len(head_A):]
    head_N = "\n".join([dialogue.background, "", NARRATOR_PERSPECTIVE, ""])
    return head_N + transcript


_warned_other = False


def build_narrator_prompt_parts(dialogue: MultiTurnDialogue, up_to_turn: int) -> Tuple[str, str]:
    """(context, query) for role N. The query is the dialogue's own query, as for A/B. The paper
    datasets ask a fixed "Does the Follower know ...?" with no {other} placeholder; if one is ever
    present, it is filled with agent_names[1] (what role A gets), and a warning is printed."""
    global _warned_other
    context = build_narrator_context(dialogue, up_to_turn)
    query = dialogue.query
    if "{other}" in query:
        if not _warned_other:
            print("WARNING: query contains {other}; narrator fills it with agent_names[1] "
                  f"({dialogue.agent_names[1]!r}), matching role A's query.")
            _warned_other = True
        query = query.replace("{other}", dialogue.agent_names[1])
    return context, query


def build_prompt_parts(dialogue: MultiTurnDialogue, role: str, up_to_turn: int) -> Tuple[str, str]:
    if role == "N":
        return build_narrator_prompt_parts(dialogue, up_to_turn)
    return _build_probe_prompt_parts(dialogue, role, up_to_turn)


# ---------------------------------------------------------------------------
# Probe subclass
# ---------------------------------------------------------------------------

class NarratorProbe(LLMProbe):
    """LLMProbe plus a role "N". Roles "A"/"B" go through LLMProbe.probe_dialogue unchanged."""

    def probe_dialogue(self, dialogue, role, return_layers=None, positions=("answer",)):
        if role != "N":
            return super().probe_dialogue(dialogue, role, return_layers=return_layers,
                                          positions=positions)
        if return_layers is None:
            return_layers = [-1]
        # Same structure as LLMProbe.probe_dialogue: all n_turns prompts of one (dialogue, role)
        # in one probe_turn_batch call, so padding and numerics match roles A/B.
        contexts, queries = [], []
        for t in range(dialogue.n_turns):
            c, q = build_narrator_prompt_parts(dialogue, up_to_turn=t)
            contexts.append(c)
            queries.append(q)
        prompts = [c + q for c, q in zip(contexts, queries)]
        batch = self.probe_turn_batch(prompts, contexts=contexts, return_layers=return_layers,
                                      positions=positions)
        return dict(
            hidden_states=[r["hidden_states"] for r in batch],
            predictions=[r["prediction"] for r in batch],
            true_logits=[r["true_logit"] for r in batch],
            false_logits=[r["false_logit"] for r in batch],
            p_true=[r["p_true"] for r in batch],
        )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _git_sha() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_ROOT),
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def run_narrator(args: argparse.Namespace) -> Dict:
    t0 = time.time()
    roles = list(dict.fromkeys(args.roles))  # dedupe, keep order
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Same dialogue loading as run_experiment.py: out_dir/dialogues.jsonl is the cache; the
    # paper runs pre-copied the input JSONL there, so it's loaded rather than generated.
    dataset = _load_or_generate_dialogues(
        args.input_jsonl, str(out_dir / "dialogues.jsonl"), n_turns=args.n_turns,
        n_agents_filter=args.n_agents_filter, max_records=args.n_scenarios * 3, seed=args.seed,
    )
    dialogues = dataset.dialogues[:args.n_scenarios]
    print(f"Using {len(dialogues)} dialogues; roles={roles}")
    print(f"Event profile (scripted): {check_event_profile(dialogues)}")

    # Narrator prompt example for review: episode 0, turn 2 (or the last turn if shorter).
    if dialogues:
        d0 = dialogues[0]
        t_ex = min(2, d0.n_turns - 1)
        c, q = build_narrator_prompt_parts(d0, t_ex)
        example = c + q
        (out_dir / "narrator_prompt_example.txt").write_text(example)
        print(f"--- Narrator prompt ({d0.scenario_id}, turn {t_ex}) ---\n{example}\n--- end ---")

    probe_layers = _parse_layers(args.probe_layers)
    print(f"Loading model {args.model_id}...")
    probe = NarratorProbe(
        args.model_id, device="auto", dtype=args.dtype, load_in_4bit=args.load_4bit,
        apply_chat_template=args.apply_chat_template,
        enable_thinking={"true": True, "false": False, None: None}[args.enable_thinking],
    )
    abs_layers = probe._resolve_layers(probe_layers)
    last_layer = max(abs_layers)  # same rule as run_experiment.py
    positions = args.probe_positions

    buffers = {r: {p: {l: [] for l in abs_layers} for p in positions} for r in roles}
    events_path = out_dir / "narrator_events.jsonl"
    n_correct = {r: 0 for r in roles}
    n_rows = 0
    t_infer = time.time()
    with open(events_path, "w") as f_ev:
        for di, dialogue in enumerate(dialogues):
            if di % 10 == 0:
                print(f"  Dialogue {di}/{len(dialogues)}  ({time.time() - t_infer:.0f}s)", flush=True)
            res = {r: probe.probe_dialogue(dialogue, role=r, return_layers=probe_layers,
                                           positions=positions) for r in roles}
            for t in range(dialogue.n_turns):
                gt_A_t, gt_B_t = dialogue.gt_at_turn(t)
                rec = dict(scenario_id=dialogue.scenario_id, turn_idx=t,
                           speaker=dialogue.turns[t].speaker,
                           gt_A_knows=dialogue.gt_A_knows, gt_B_knows=dialogue.gt_B_knows,
                           gt_A_at_turn=gt_A_t, gt_B_at_turn=gt_B_t,
                           expected_event_type=dialogue.turns[t].expected_event_type)
                for r in roles:
                    pred = res[r]["predictions"][t]
                    # Every role is graded against gt_B_at_t, as run_experiment.py grades A and
                    # B: the query asks whether the Follower knows.
                    correct = pred == str(gt_B_t)
                    n_correct[r] += int(correct)
                    rec.update({f"prediction_{r}": pred, f"correct_{r}": correct,
                                f"true_logit_{r}": res[r]["true_logits"][t],
                                f"false_logit_{r}": res[r]["false_logits"][t],
                                f"p_true_{r}": res[r]["p_true"][t]})
                    hs_t = res[r]["hidden_states"][t]
                    for p in positions:
                        for l in abs_layers:
                            buffers[r][p][l].append(hs_t[p][l])
                f_ev.write(json.dumps(rec) + "\n")
                n_rows += 1
    infer_s = time.time() - t_infer

    activation_files: Dict[str, Dict[str, str]] = {}
    for r in roles:
        for p in positions:
            for l in abs_layers:
                X = np.asarray(buffers[r][p][l], dtype=np.float32)
                fname = f"x{r}_last.npy" if (p == "answer" and l == last_layer) \
                    else _activation_filename(r, p, l)
                np.save(out_dir / fname, X)
                activation_files.setdefault(f"{p}_L{l}", {})[r] = fname

    results = dict(
        model_id=args.model_id, roles=roles, n_scenarios=len(dialogues), n_rows=n_rows,
        probe_positions=positions, probe_layers_abs=abs_layers, last_layer=last_layer,
        activation_files=activation_files,
        accuracy_vs_gt_B_at_turn={r: n_correct[r] / max(n_rows, 1) for r in roles},
        narrator_perspective=NARRATOR_PERSPECTIVE,
        meta=dict(git_sha=_git_sha(), args=vars(args), wall_clock_s=time.time() - t0,
                  inference_s=infer_s, n_rows=n_rows),
    )
    with open(out_dir / "narrator_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Accuracy vs gt_B_at_turn: {results['accuracy_vs_gt_B_at_turn']}")
    print(f"Inference {infer_s:.1f}s for {len(dialogues)} episodes x {len(roles)} roles. "
          f"Saved to {out_dir}")
    return results


def main():
    ap = argparse.ArgumentParser(description="WP-F narrator baseline: hidden-state extraction")
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--input_jsonl", required=True,
                    help="Dialogue JSONL. Copied/cached at <output_dir>/dialogues.jsonl, as in "
                         "run_experiment.py; if that cache exists it is used instead.")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--roles", nargs="+", default=["N"], choices=list(ROLES),
                    help="Roles to probe: any of A (Director), B (Follower), N (Narrator).")
    ap.add_argument("--n_turns", type=int, default=3, help="Only used if dialogues are generated.")
    ap.add_argument("--n_agents_filter", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--probe_layers", nargs="+", default=["-1", "-6", "-12", "-18"])
    ap.add_argument("--probe_positions", nargs="+", default=["answer", "context_end"],
                    choices=["answer", "context_end"])
    ap.add_argument("--n_scenarios", type=int, default=2000)
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--apply_chat_template", action="store_true")
    ap.add_argument("--enable_thinking", choices=["true", "false"], default=None)
    run_narrator(ap.parse_args())


if __name__ == "__main__":
    main()
