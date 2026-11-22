"""
Correctness check for probe_turn_batch / the now-batched probe_dialogue (llm_probe.py).

The batching change is a pure speed optimization: probe_dialogue used to call probe_turn
once per turn (one forward pass each); it now builds all of a dialogue's turn prompts
upfront and runs them through probe_turn_batch in a single forward pass. The correctness
argument (right-padding + causal attention means padding never touches a real token's
hidden state -- see probe_turn_batch's docstring) is exact in principle, but floating-point
matmul is not strictly associative, so a batched forward pass on a real GPU/kernel can differ
from the single-item pass by a small amount of legitimate numerical noise. This script
quantifies that noise directly, on the actual model and hardware the real run will use,
rather than asking anyone to trust the argument on faith.

For each of a few dialogues and both agent roles, this runs the SAME turns through:
  (a) the old path -- probe_turn called once per turn (unbatched, matches pre-batching
      behavior exactly)
  (b) the new path -- probe_dialogue (now internally batched via probe_turn_batch)
and reports, per turn: whether the True/False prediction matches, the true/false logit and
p_true differences, and the max absolute / cosine-similarity difference between every
requested (position, layer) hidden-state vector.

Read-only: loads a model and a dialogue JSONL, writes nothing. Exits 1 if any prediction
disagrees or any numerical difference exceeds --tol (default generous enough for legitimate
bf16 batched-matmul noise, tight enough to catch an indexing bug).

Usage:
    python -m exp_1_communicative_s5.verify_batched_probe \
        --model_id google/gemma-2-2b-it \
        --input_jsonl exp_1_communicative_s5/data/mirror_task_dialogues_asymmetric_n2000.jsonl \
        --n_dialogues 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from exp_1_communicative_s5.dataset import DialogueDataset
from exp_1_communicative_s5.llm_probe import LLMProbe, _build_probe_prompt_parts


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", required=True)
    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--n_dialogues", type=int, default=5)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--load_4bit", action="store_true")
    p.add_argument("--probe_layers", nargs="+", default=["-1", "-6", "-12", "-18"])
    p.add_argument("--probe_positions", nargs="+", default=["answer", "context_end"])
    p.add_argument("--apply_chat_template", action="store_true")
    p.add_argument("--enable_thinking", choices=["true", "false"], default=None)
    p.add_argument("--tol_logit", type=float, default=0.05,
                    help="Max allowed |old - new| for true_logit/false_logit.")
    p.add_argument("--tol_p_true", type=float, default=0.01,
                    help="Max allowed |old - new| for p_true.")
    p.add_argument("--tol_hidden_cos", type=float, default=0.999,
                    help="Min allowed cosine similarity between old/new hidden-state vectors.")
    args = p.parse_args()

    probe_layers = [int(x) for x in args.probe_layers]
    positions = list(args.probe_positions)

    ds = DialogueDataset(args.input_jsonl, n_agents_filter=None, max_items=args.n_dialogues)
    if not ds.dialogues:
        print("FAIL: no dialogues loaded from", args.input_jsonl)
        return 1

    print("=" * 76)
    print(f"Batched-probe verification: {args.model_id}  (dtype={args.dtype})")
    print("=" * 76)

    probe = LLMProbe(
        args.model_id, device="auto", dtype=args.dtype, load_in_4bit=args.load_4bit,
        apply_chat_template=args.apply_chat_template,
        enable_thinking={"true": True, "false": False, None: None}[args.enable_thinking],
    )
    abs_layers = probe._resolve_layers(probe_layers)
    print(f"n_layers={probe.n_layers} | probe layers {probe_layers} -> {abs_layers} "
          f"| positions {positions}\n")

    failures = []
    max_logit_diff = 0.0
    max_p_true_diff = 0.0
    min_hidden_cos = 1.0
    max_hidden_abs = 0.0
    n_compared = 0

    for d_idx, dialogue in enumerate(ds.dialogues):
        for role in ("A", "B"):
            # (a) old path: one probe_turn call per turn, exactly as before batching.
            old_results = []
            for t in range(dialogue.n_turns):
                context, query = _build_probe_prompt_parts(dialogue, role, up_to_turn=t)
                old_results.append(probe.probe_turn(
                    context + query, return_layers=probe_layers, context=context,
                    positions=positions,
                ))

            # (b) new path: probe_dialogue, now internally batched.
            new = probe.probe_dialogue(
                dialogue, role=role, return_layers=probe_layers, positions=positions,
            )

            for t in range(dialogue.n_turns):
                old = old_results[t]
                tag = f"dialogue {d_idx} role {role} turn {t}"

                if old["prediction"] != new["predictions"][t]:
                    failures.append(f"{tag}: prediction mismatch old={old['prediction']!r} "
                                     f"new={new['predictions'][t]!r}")

                logit_diff = max(
                    abs(old["true_logit"] - new["true_logits"][t]),
                    abs(old["false_logit"] - new["false_logits"][t]),
                )
                max_logit_diff = max(max_logit_diff, logit_diff)
                if logit_diff > args.tol_logit:
                    failures.append(f"{tag}: logit diff {logit_diff:.4f} > tol {args.tol_logit}")

                p_diff = abs(old["p_true"] - new["p_true"][t])
                max_p_true_diff = max(max_p_true_diff, p_diff)
                if p_diff > args.tol_p_true:
                    failures.append(f"{tag}: p_true diff {p_diff:.4f} > tol {args.tol_p_true}")

                for pos_name in positions:
                    for layer_idx in abs_layers:
                        h_old = old["hidden_states"][pos_name][layer_idx]
                        h_new = new["hidden_states"][t][pos_name][layer_idx]
                        cos = _cosine(h_old, h_new)
                        abs_diff = float(np.max(np.abs(h_old - h_new)))
                        n_compared += 1
                        min_hidden_cos = min(min_hidden_cos, cos)
                        max_hidden_abs = max(max_hidden_abs, abs_diff)
                        if cos < args.tol_hidden_cos:
                            failures.append(
                                f"{tag} pos={pos_name} layer={layer_idx}: cosine {cos:.6f} "
                                f"< tol {args.tol_hidden_cos} (max abs diff {abs_diff:.4g})"
                            )

        print(f"  dialogue {d_idx} done")

    print(f"\nCompared {n_compared} hidden-state vectors across "
          f"{len(ds.dialogues)} dialogues x 2 roles.")
    print(f"  max |logit diff|   = {max_logit_diff:.4g}  (tol {args.tol_logit})")
    print(f"  max |p_true diff|  = {max_p_true_diff:.4g}  (tol {args.tol_p_true})")
    print(f"  min hidden cosine  = {min_hidden_cos:.6f}  (tol {args.tol_hidden_cos})")
    print(f"  max hidden |diff|  = {max_hidden_abs:.4g}  (reported only, no tol)")

    if failures:
        print(f"\nFAIL: {len(failures)} mismatch(es) exceeded tolerance:")
        for f in failures[:20]:
            print(f"  - {f}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more")
        return 1

    print("\nPASS: batched probe_dialogue matches the unbatched probe_turn path "
          "within tolerance on every prediction, logit, and hidden-state vector checked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
