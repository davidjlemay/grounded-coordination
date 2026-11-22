"""
Main driver: generate dialogues → run LLM probing → log events → compute grounding metrics.

Usage:
    python run_experiment.py \\
        --model_id google/gemma-2-2b-it \\
        --input_jsonl path/to/belieftrack_enumerated.jsonl \\
        --output_dir outputs/gemma-2b/ \\
        --n_turns 3 --n_scenarios 200 --probe_layers -1 -6 -12 -18
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# Ensure AgentAlignment is importable
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from utils.event_logger import EventLogger
from utils.grounding_estimator import grounding_metrics_from_activations, grounding_metrics_all_layers
from utils.subspace_id import detect_event_exogenous, check_identifiability_conditions, em_bootstrap

from .dialogue_generator import generate_dialogue, check_event_profile
from .dataset import DialogueDataset
from .llm_probe import LLMProbe


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_or_generate_dialogues(
    input_jsonl: str,
    dialogue_cache: str,
    n_turns: int,
    n_agents_filter: List[int],
    max_records: int,
    seed: int,
) -> DialogueDataset:
    """Generate dialogue JSONL (or load from cache) then wrap in DialogueDataset."""
    cache_path = Path(dialogue_cache)
    if cache_path.exists():
        print(f"Loading cached dialogues from {cache_path}")
    else:
        print(f"Generating dialogues from {input_jsonl}...")
        from .dialogue_generator import generate_dataset
        n_written = generate_dataset(
            input_jsonl, str(cache_path),
            n_turns=n_turns,
            n_agents_filter=n_agents_filter,
            max_records=max_records * 2,  # generate more, filter later
            seed=seed,
        )
        print(f"  Wrote {n_written} dialogues.")

    return DialogueDataset(str(cache_path), n_agents_filter=n_agents_filter)


def _parse_layers(layer_strs: List[str]) -> List[int]:
    return [int(l) for l in layer_strs]


def _activation_filename(agent: str, position: str, layer: int) -> str:
    return f"x{agent}_{position}_L{layer}.npy"


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def run_experiment(args: argparse.Namespace) -> Dict:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Generate / load dialogues ---
    dialogue_cache = out_dir / "dialogues.jsonl"
    dataset = _load_or_generate_dialogues(
        args.input_jsonl,
        str(dialogue_cache),
        n_turns=args.n_turns,
        n_agents_filter=args.n_agents_filter,
        max_records=args.n_scenarios * 3,
        seed=args.seed,
    )
    dialogues = dataset.dialogues[:args.n_scenarios]
    print(f"Using {len(dialogues)} dialogues.")

    # Check event profile
    profile = check_event_profile(dialogues)
    print(f"Event profile: {profile}")
    if not (profile["C2_has_disagree"] and profile["C3_has_resolve"]):
        print("WARNING: C2 or C3 not satisfied in event profile. Grounding estimator may fail.")

    # --- Step 2: Load LLM ---
    probe_layers = _parse_layers(args.probe_layers)
    print(f"Loading model {args.model_id}...")
    probe = LLMProbe(
        args.model_id,
        device="auto",
        dtype=args.dtype,
        load_in_4bit=args.load_4bit,
        apply_chat_template=args.apply_chat_template,
        enable_thinking={"true": True, "false": False, None: None}[args.enable_thinking],
    )

    # --- Step 3: Run inference and collect activations ---
    event_log_path = out_dir / "events.jsonl"
    abs_layers = probe._resolve_layers(probe_layers)
    probe_positions = args.probe_positions
    # buffers: {position_name: {layer_idx: List[np.ndarray]}}
    buffers_A: Dict[str, Dict[int, List[np.ndarray]]] = {p: {l: [] for l in abs_layers} for p in probe_positions}
    buffers_B: Dict[str, Dict[int, List[np.ndarray]]] = {p: {l: [] for l in abs_layers} for p in probe_positions}
    all_events: List[str] = []

    with EventLogger(str(event_log_path)) as logger:
        for dial_idx, dialogue in enumerate(dialogues):
            if dial_idx % 10 == 0:
                print(f"  Dialogue {dial_idx}/{len(dialogues)}...")

            result_A = probe.probe_dialogue(dialogue, role="A", return_layers=probe_layers, positions=probe_positions)
            result_B = probe.probe_dialogue(dialogue, role="B", return_layers=probe_layers, positions=probe_positions)

            prev_event = "null"
            for t in range(dialogue.n_turns):
                pred_A_on_B = result_A["predictions"][t]  # LLM A's True/False answer
                pred_B_on_A = result_B["predictions"][t]  # LLM B's True/False answer
                p_true_A_t = result_A["p_true"][t]
                p_true_B_t = result_B["p_true"][t]
                # Whether the hard prediction (true_logit/false_logit, max-per-side across
                # spellings) agrees with the forced-choice p_true (summed mass across all
                # spellings, then renormalized) -- see LLMProbe._get_tf_logits' docstring: these
                # can disagree by construction when one side's single strongest spelling beats
                # the other's max but loses once every spelling's mass is summed. Logged so the
                # disagreement rate is visible per run instead of needing a post-hoc join.
                p_true_agrees_A = (pred_A_on_B == "True") == (p_true_A_t >= 0.5)
                p_true_agrees_B = (pred_B_on_A == "True") == (p_true_B_t >= 0.5)

                # Use per-turn ground truth so dynamic scenarios (e.g. mirror task)
                # are evaluated correctly at intermediate turns, not just at the
                # terminal state.  For epistemic scenarios speaker/listener_knows
                # are static so this is equivalent to the fixed gt_A/gt_B_knows.
                #
                # Both roles are graded against gt_B_at_t, not a crossed A/B pairing: every
                # dialogue generator actually in use (mirror_task*, egocentric_probe_generator)
                # asks both agents the identical fixed query "Does the Follower know...?", so
                # both answers are claims about B's state. The crossed pairing this replaced
                # (correct_B vs gt_A_at_t) is only correct for dialogue_generator.py's own
                # {other}-templated query, which no dataset in this project currently uses --
                # see notes/qwen2.5_32b_second_cluster_replication.md §4.
                gt_A_at_t, gt_B_at_t = dialogue.gt_at_turn(t)
                correct_A = (pred_A_on_B == str(gt_B_at_t))
                correct_B = (pred_B_on_A == str(gt_B_at_t))

                event = detect_event_exogenous(correct_A, correct_B, prev_event)
                all_events.append(event)

                logger.log(
                    scenario_id=dialogue.scenario_id,
                    turn_idx=t,
                    event_type=event,
                    speaker=dialogue.turns[t].speaker,
                    gt_A_knows=dialogue.gt_A_knows,
                    gt_B_knows=dialogue.gt_B_knows,
                    # Per-turn ground truth (gt_at_turn), distinct from the two constant/
                    # terminal fields above -- this is the correct label for probing whether a
                    # layer/position's hidden state encodes the agent's CURRENT epistemic state
                    # at turn t (it's what correct_A/correct_B are actually graded against, and
                    # can differ from gt_A_knows/gt_B_knows at intermediate turns in dynamic
                    # scenarios). Not logged before this session; needed for the earlier-layer/
                    # position probing-classifier diagnostic (notes/v2_mirror_task_h1_h2_diagnosis.md).
                    gt_A_at_turn=gt_A_at_t,
                    gt_B_at_turn=gt_B_at_t,
                    llm_A_predicts_B_knows=pred_A_on_B,
                    llm_B_predicts_A_knows=pred_B_on_A,
                    expected_event_type=dialogue.turns[t].expected_event_type,
                    true_logit_A=result_A["true_logits"][t],
                    false_logit_A=result_A["false_logits"][t],
                    true_logit_B=result_B["true_logits"][t],
                    false_logit_B=result_B["false_logits"][t],
                    # Forced-choice P(True), summed across True/False surface spellings and
                    # renormalized -- see LLMProbe._get_tf_logits. Added alongside the
                    # true_logit/false_logit-derived hard prediction above, not replacing it.
                    p_true_A=p_true_A_t,
                    p_true_B=p_true_B_t,
                    p_true_agrees_A=p_true_agrees_A,
                    p_true_agrees_B=p_true_agrees_B,
                )
                prev_event = event

                # Accumulate hidden states per (position, layer)
                for pos_name in probe_positions:
                    hs_A_t = result_A["hidden_states"][t].get(pos_name, {})
                    hs_B_t = result_B["hidden_states"][t].get(pos_name, {})
                    for abs_l in abs_layers:
                        hs_A = hs_A_t.get(abs_l)
                        hs_B = hs_B_t.get(abs_l)
                        if hs_A is not None:
                            buffers_A[pos_name][abs_l].append(hs_A)
                        if hs_B is not None:
                            buffers_B[pos_name][abs_l].append(hs_B)

    # --- Step 4: Compute grounding metrics ---
    # Primary pipeline (H1/H2/invariant_core/etc.) stays on the "answer" position only, exactly
    # as before probe_positions existed -- any additional positions (e.g. "context_end") are
    # saved to disk below for offline probing, not fed into this primary analysis.
    print("Computing grounding metrics...")
    xA_layers = {l: np.array(buffers_A["answer"][l]) for l in abs_layers if buffers_A["answer"][l]}
    xB_layers = {l: np.array(buffers_B["answer"][l]) for l in abs_layers if buffers_B["answer"][l]}

    # Primary: last layer. max(), not abs_layers[-1] -- abs_layers preserves --probe_layers'
    # CLI order (e.g. [-1,-6,-12] resolves to [true_final, mid, shallow] in that order), so
    # its last LIST element is whichever layer was specified last on the command line, not
    # necessarily the model's actual final transformer layer. max() is order-independent and
    # always the true final layer regardless of how --probe_layers was specified. Fixed
    # 2026-09-02: before this, "last_layer"/xA_last.npy/metrics_last_layer silently held the
    # shallowest of the three default probe_layers (resolved from -12), not the true final
    # layer -- see notes/v2_mirror_task_h1_h2_diagnosis.md. Deliberately NOT reprocessing prior
    # runs' saved results under the old (buggy) meaning; this only changes runs going forward.
    last_layer = max(abs_layers)
    xA = xA_layers[last_layer]
    xB = xB_layers[last_layer]

    # Identifiability conditions
    id_check = check_identifiability_conditions(all_events, xA, xB)
    print(f"Identifiability: {id_check}")

    # Full grounding metrics
    metrics_last = grounding_metrics_from_activations(xA, xB, all_events)
    print(f"PR (last layer): {metrics_last['PR']:.3f}  "
          f"null: {metrics_last['null_mean']:.3f}±{metrics_last['null_std']:.3f}  "
          f"significant: {metrics_last['pr_significant']}")

    # Per-layer metrics
    metrics_all_layers = grounding_metrics_all_layers(xA_layers, xB_layers, all_events)

    # EM bootstrap
    bootstrap = em_bootstrap(xA, xB, all_events)
    print(f"EM bootstrap: converged={bootstrap['converged']} in {bootstrap['n_iters_to_converge']} iters")

    # --- Step 5: Save activations for offline analysis ---
    # xA_last.npy/xB_last.npy (answer position, last layer) are the primary pipeline's inputs
    # and keep their existing filenames/meaning unchanged. Every other (position, layer)
    # combination actually captured -- e.g. "context_end" at any layer, or "answer" at the
    # non-last probed layers -- is saved alongside under a systematic name, for the offline
    # probing-classifier diagnostic (does a layer/position the final-token answer doesn't use
    # still linearly decode the scripted ground-truth condition) without needing to re-run
    # inference. `activation_files` in results.json records what's actually on disk.
    np.save(out_dir / "xA_last.npy", xA)
    np.save(out_dir / "xB_last.npy", xB)
    np.save(out_dir / "events.npy", np.array(all_events))

    activation_files: Dict[str, str] = {}
    for pos_name in probe_positions:
        for l in abs_layers:
            if pos_name == "answer" and l == last_layer:
                continue  # already saved as xA_last.npy/xB_last.npy
            xA_pl = np.array(buffers_A[pos_name][l]) if buffers_A[pos_name][l] else None
            xB_pl = np.array(buffers_B[pos_name][l]) if buffers_B[pos_name][l] else None
            if xA_pl is None or xB_pl is None:
                continue
            fname_A = _activation_filename("A", pos_name, l)
            fname_B = _activation_filename("B", pos_name, l)
            np.save(out_dir / fname_A, xA_pl)
            np.save(out_dir / fname_B, xB_pl)
            activation_files[f"{pos_name}_L{l}"] = dict(A=fname_A, B=fname_B)

    # --- Step 6: Save results ---
    results = dict(
        model_id=args.model_id,
        n_scenarios=len(dialogues),
        n_turns=args.n_turns,
        event_profile=profile,
        identifiability=id_check,
        metrics_last_layer=metrics_last,
        metrics_all_layers={str(k): v for k, v in metrics_all_layers.items()},
        bootstrap=dict(
            converged=bootstrap["converged"],
            n_iters=bootstrap["n_iters_to_converge"],
            angle_history=bootstrap["angle_history"],
        ),
        probe_positions=probe_positions,
        probe_layers_abs=abs_layers,
        last_layer=last_layer,
        activation_files=activation_files,  # {"{position}_L{layer}": {"A": filename, "B": filename}}
    )

    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {out_dir}")
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Grounded Other-Models: LLM alignment probing")
    parser.add_argument("--model_id", required=True, help="HuggingFace model ID")
    parser.add_argument("--input_jsonl", required=True, help="How_Many_Minds JSONL path")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument("--n_turns", type=int, default=3)
    parser.add_argument("--n_agents_filter", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--probe_layers", nargs="+", default=["-1", "-6", "-12", "-18"],
                        help="Transformer layers to probe (negative indexing ok). Default spans "
                             "true-final/before-final/mid/shallow depth. Note these are fixed "
                             "offsets from the end, not proportional depth -- for models of very "
                             "different total layer counts (e.g. comparing a 2-3B and a 7-14B "
                             "model), the same offsets land at different relative depths; pass "
                             "explicit values per model if that matters for the comparison.")
    parser.add_argument(
        "--probe_positions", nargs="+", default=["answer"], choices=["answer", "context_end"],
        help="Token position(s) to read hidden states from, per turn. 'answer' (default) is "
             "the last real token of the full prompt, where the model is about to emit its "
             "True/False answer -- this is what the primary H1/H2/invariant_core pipeline uses "
             "and its meaning is unchanged from before this flag existed. 'context_end' is the "
             "last token of the dialogue context, before the yes/no query is appended -- lets "
             "an offline probe check whether the model's internal state already encodes the "
             "disambiguating content even when the final answer-token logit doesn't reflect it "
             "(see notes/v2_mirror_task_h1_h2_diagnosis.md). Passing both costs no extra model "
             "forward passes (same activations, different position slices); only adds npy "
             "files (see activation_files in results.json) and disk space.",
    )
    parser.add_argument("--n_scenarios", type=int, default=200)
    parser.add_argument("--load_4bit", action="store_true", help="Load model in 4-bit quantization")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16",
                        help="Model dtype (ignored if --load_4bit). Fall back to fp32 if you hit "
                             "\"triu_tril_cuda_template not implemented for 'BFloat16'\" -- that's "
                             "a torch<2.1 CUDA kernel gap, not a bug in this code. Avoid fp16 for "
                             "Gemma2 (attention softcapping can overflow fp16's range).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--apply_chat_template", action="store_true",
                        help="Run the prompt through tokenizer.apply_chat_template instead of "
                             "the raw context+query string. Off by default -- every existing "
                             "model's behavior is unaffected unless this is passed. Needed to "
                             "reach --enable_thinking on reasoning-capable models (Qwen3).")
    parser.add_argument("--enable_thinking", choices=["true", "false"], default=None,
                        help="Forwarded to apply_chat_template (only meaningful with "
                             "--apply_chat_template, and only on templates that define this "
                             "variable, e.g. Qwen3). The True/False choice is still forced from "
                             "the position where generation would start -- before any <think> "
                             "content -- via the same single forward pass used for every other "
                             "model, not by letting the model actually generate a reasoning "
                             "block. Omit to leave the template's own default behavior alone.")
    args = parser.parse_args()

    run_experiment(args)


if __name__ == "__main__":
    main()
