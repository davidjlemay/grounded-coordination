"""Pre-flight check before committing a full GPU allocation to a new model.

run_experiment.py at N=2000 is ~16000 forward passes; on a 32B that is hours of GPU time.
Three failure modes have already cost a full run each in this project and none of them raises
an exception -- they produce a complete, plausible-looking outputs/ directory whose predictions
carry no signal:

  1. True/False token-id resolution. Qwen2.5's byte-level BPE stores "ĠTrue"/"ĠFalse", and the
     original convert_tokens_to_ids() lookup silently returned the bare "True"/"False" ids
     instead, giving a near-constant prediction regardless of context (see
     llm_probe._get_tf_logits' docstring). llm_probe resolves via encode() now, but the failure
     is tokenizer-specific and has to be re-checked per model family.
  2. Content-insensitive read-out. Even with the right ids, a model can emit an essentially
     constant answer across every turn and scenario. A constant prediction column makes
     detect_event_exogenous degenerate and makes the probing classifier's target single-class.
  3. Non-finite hidden states. fp16 overflows Gemma2's attention-logit softcapping (see
     LLMProbe.__init__'s dtype note); the resulting NaNs propagate silently into the saved .npy
     activations and only surface much later as NaN metrics.

This runs a handful of dialogues through the real LLMProbe path and reports all three, plus
per-dialogue wall time so the full run can be costed before it is submitted.

Usage (needs a GPU -- see slurm_smoke_mila.sh):
    python -m exp_1_communicative_s5.smoke_test_model \
        --model_id Qwen/Qwen2.5-14B-Instruct \
        --input_jsonl exp_1_communicative_s5/data/mirror_task_dialogues_asymmetric_n2000.jsonl \
        --n_dialogues 8

Exit code 1 on any detected failure mode, so a SLURM chain can stop before the expensive job.
Read-only: loads a model and a dialogue JSONL, writes nothing.
"""
from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from exp_1_communicative_s5.dataset import DialogueDataset
from exp_1_communicative_s5.llm_probe import LLMProbe


def _fmt(counter: collections.Counter) -> str:
    total = sum(counter.values())
    return "  ".join(f"{k}={v} ({100 * v / total:.0f}%)" for k, v in sorted(counter.items()))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", required=True)
    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--n_dialogues", type=int, default=8)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--load_4bit", action="store_true")
    # Same defaults as slurm_mila.sh, so the smoke test exercises exactly the (position, layer)
    # set the real run will capture -- a layer index that resolves out of range on a model with
    # a different depth must fail here, not three hours into the full job.
    p.add_argument("--probe_layers", nargs="+", default=["-1", "-6", "-12", "-18"])
    p.add_argument("--probe_positions", nargs="+", default=["answer", "context_end"])
    p.add_argument("--n_scenarios_full", type=int, default=2000,
                   help="Only used to extrapolate full-run wall time from this sample.")
    p.add_argument("--apply_chat_template", action="store_true",
                   help="See run_experiment.py --apply_chat_template. Off by default.")
    p.add_argument("--enable_thinking", choices=["true", "false"], default=None,
                   help="See run_experiment.py --enable_thinking.")
    args = p.parse_args()

    probe_layers = [int(x) for x in args.probe_layers]
    # failures = the run would be broken (nothing usable comes out). warnings = a known,
    # documented property of this testbed that changes how the results must be read but does
    # not make the run worthless. Only failures set the exit code, so a SLURM chain stops on a
    # real fault and proceeds on an expected one.
    failures, warnings = [], []

    print("=" * 76)
    print(f"Smoke test: {args.model_id}  (dtype={args.dtype}, 4bit={args.load_4bit})")
    print("=" * 76)

    ds = DialogueDataset(args.input_jsonl, n_agents_filter=None, max_items=args.n_dialogues)
    if not ds.dialogues:
        print("FAIL: no dialogues loaded from", args.input_jsonl)
        return 1
    d0 = ds.dialogues[0]
    print(f"Dialogues: {len(ds.dialogues)} from {args.input_jsonl}")
    print(f"  n_turns={d0.n_turns}  agents={d0.agent_names}")
    print(f"  query: {d0.query!r}")

    t0 = time.time()
    probe = LLMProbe(
        args.model_id, device="auto", dtype=args.dtype, load_in_4bit=args.load_4bit,
        apply_chat_template=args.apply_chat_template,
        enable_thinking={"true": True, "false": False, None: None}[args.enable_thinking],
    )
    load_s = time.time() - t0
    abs_layers = probe._resolve_layers(probe_layers)
    print(f"\nModel loaded in {load_s:.0f}s | n_layers={probe.n_layers} "
          f"| probe layers {probe_layers} -> {abs_layers}")

    # ── 1. True/False token ids ──────────────────────────────────────────────────────────
    # Mirrors _get_tf_logits' own encode()-based resolution, so what is printed is the set of
    # ids it will actually read -- not an independent guess at the vocab.
    tok = probe.tokenizer

    def first_ids(spellings):
        out, seen = [], set()
        for s in spellings:
            enc = tok.encode(s, add_special_tokens=False)
            if enc and enc[0] not in seen:
                out.append((s, enc[0], tok.convert_ids_to_tokens(enc[0])))
                seen.add(enc[0])
        return out

    true_ids = first_ids([" True", "True", " true", "true"])
    false_ids = first_ids([" False", "False", " false", "false"])
    print("\n--- 1. True/False token resolution ---")
    print(f"  True  -> {true_ids}")
    print(f"  False -> {false_ids}")
    overlap = {i for _, i, _ in true_ids} & {i for _, i, _ in false_ids}
    if overlap:
        print(f"  FAIL: True and False share token ids {overlap} -- the read-out cannot separate them.")
        failures.append("token ids overlap")
    elif not true_ids or not false_ids:
        print("  FAIL: a spelling set resolved to nothing.")
        failures.append("empty token id set")
    else:
        print("  OK: distinct ids for both.")

    # ── run the real probe path ──────────────────────────────────────────────────────────
    preds = {"A": collections.Counter(), "B": collections.Counter()}
    gaps = {"A": [], "B": []}
    # The mirror-task query names the Follower, so BOTH roles are asked about the Follower's
    # state (gt_B), and run_experiment.py grades both roles against gt_B accordingly (see
    # notes/gt_b_target_fix_assessment.md -- role B was graded against gt_A before that fix).
    # Both agreements are still reported here so a stale reintroduction of that bug would show
    # up as hits_gtA tracking accuracy instead of hits_gtB, rather than as a silent regression.
    hits_gtB = {"A": 0, "B": 0}
    hits_gtA = {"A": 0, "B": 0}
    # Per-turn, not just pooled: the reference numbers in notes/v2_mirror_task_h1_h2_diagnosis.md
    # (l.194-195, l.394) are reported turn-by-turn, because the informative distinction is *when*
    # the answer starts varying -- Qwen2.5-14B is uniformly "False" at turns 0-1 (correctly:
    # nothing has been revealed yet) and only diverges from turn 2, whereas Gemma-2-9b varies
    # already at turn 0. A pooled percentage cannot tell those two apart, or tell either of them
    # apart from a genuinely constant predictor.
    preds_by_turn = {"A": collections.defaultdict(collections.Counter),
                     "B": collections.defaultdict(collections.Counter)}
    # Accuracy per turn, alongside gt_B's own per-turn distribution. The distribution is not
    # decoration: a role that answers with the majority class every turn scores whatever the
    # base rate is, which is exactly how the note characterises the flat 2-3B models ("pred_A
    # accuracy matches the base rate of gt_B_knows almost exactly -- consistent with a constant
    # predictor, not content-tracking"). Without the truth column next to it, an accuracy number
    # cannot be read as evidence of tracking.
    gtB_by_turn = collections.defaultdict(collections.Counter)
    hits_by_turn = {"A": collections.defaultdict(int), "B": collections.defaultdict(int)}
    n_by_turn = collections.defaultdict(int)
    shapes, nonfinite = {}, 0

    t0 = time.time()
    for dial in ds.dialogues:
        for role in ("A", "B"):
            res = probe.probe_dialogue(
                dial, role=role, return_layers=probe_layers, positions=args.probe_positions,
            )
            for t in range(dial.n_turns):
                pred = res["predictions"][t]
                preds[role][pred] += 1
                preds_by_turn[role][t][pred] += 1
                gaps[role].append(res["true_logits"][t] - res["false_logits"][t])
                gt_A, gt_B = dial.gt_at_turn(t)
                hits_gtB[role] += int(pred == str(gt_B))
                hits_gtA[role] += int(pred == str(gt_A))
                hits_by_turn[role][t] += int(pred == str(gt_B))
                if role == "A":  # count the truth once per row, not once per role
                    gtB_by_turn[t][str(gt_B)] += 1
                    n_by_turn[t] += 1
                for pos, layers in res["hidden_states"][t].items():
                    for layer, vec in layers.items():
                        shapes[(pos, layer)] = vec.shape
                        if not np.isfinite(vec).all():
                            nonfinite += 1
    elapsed = time.time() - t0

    # ── 2. hidden states ─────────────────────────────────────────────────────────────────
    print("\n--- 2. Hidden states ---")
    for (pos, layer), shape in sorted(shapes.items()):
        print(f"  {pos:12s} layer {layer:>3}  shape={shape}")
    expected = len(args.probe_positions) * len(probe_layers)
    if len(shapes) != expected:
        print(f"  FAIL: {len(shapes)} (position, layer) slots captured, expected {expected}.")
        failures.append("missing position/layer slots")
    elif nonfinite:
        print(f"  FAIL: {nonfinite} captured vectors contain NaN/inf "
              f"-- try --dtype fp32 (see LLMProbe.__init__).")
        failures.append("non-finite hidden states")
    else:
        print(f"  OK: {len(shapes)} slots, all finite.")

    # ── 3. is the read-out content-sensitive? ────────────────────────────────────────────
    print("\n--- 3. Predictions ---")
    for role in ("A", "B"):
        n = sum(preds[role].values())
        g = np.array(gaps[role])
        print(f"  role {role}: {_fmt(preds[role])}")
        print(f"          logit gap (True-False): mean={g.mean():+.3f} std={g.std():.3f} "
              f"min={g.min():+.3f} max={g.max():+.3f}")
        print(f"          matches gt_B (the question actually asked): "
              f"{hits_gtB[role]}/{n} ({100 * hits_gtB[role] / n:.0f}%)")
        print(f"          matches gt_A (the target run_experiment.py graded role B on before "
              f"the gt_b_target_fix_assessment.md fix): "
              f"{hits_gtA[role]}/{n} ({100 * hits_gtA[role] / n:.0f}%)")
        by_turn = "  ".join(f"{t}: {dict(preds_by_turn[role][t])}"
                            for t in sorted(preds_by_turn[role]))
        print(f"          by turn:  {by_turn}")
        # NOT a failure. A flat final-token answer is the documented baseline of this testbed,
        # not a broken run: notes/v2_mirror_task_h1_h2_diagnosis.md records it for all four
        # models measured so far (Gemma-2-2b "True" on all 8000 rows, Qwen2.5-3b "False" on
        # 7996/8000), and the same note's 2026-09-04 correction shows the probing classifier
        # still reaches ~0.96 AUC on exactly those runs -- "the internal representation is
        # present and robustly decodable at 2B and 3B scale too, even though the final-token
        # read-out [...] stays completely flat". Treating it as a blocker would refuse every
        # model this project has ever run. What it does invalidate is the event labels, which
        # are derived from these predictions -- hence a warning, and hence the by-turn line
        # above so the pattern can be compared against the note's rather than just flagged.
        if len(preds[role]) < 2:
            print(f"          WARNING: role {role} is constant over {n} rows. Expected on this "
                  f"testbed (see note above); the run stays useful for the activation-based "
                  f"probe, but every event-label-derived metric inherits a constant predictor.")
            warnings.append(f"constant prediction for role {role}")

    # Per-turn table: the truth first, then each role's answers and its accuracy against it.
    # "base" is what a constant majority-class predictor would score on that turn -- a role
    # whose accuracy sits at base is not tracking content however high the number looks, which
    # is exactly how the note diagnoses the flat 2-3B models. Reading accuracy without the truth
    # column next to it is what makes a constant predictor look competent.
    print("\n  Per turn (accuracy is against gt_B, the state the query actually asks about):")
    print(f"    {'turn':>4}  {'gt_B (truth)':>24} {'base':>5}  "
          f"{'role A answers':>24} {'acc':>5}  {'role B answers':>24} {'acc':>5}")
    for t in sorted(n_by_turn):
        n_t = n_by_turn[t]
        base = max(gtB_by_turn[t].values()) / n_t
        row = f"    {t:>4}  {str(dict(gtB_by_turn[t])):>24} {100 * base:>4.0f}%"
        for role in ("A", "B"):
            acc = hits_by_turn[role][t] / n_t
            row += f"  {str(dict(preds_by_turn[role][t])):>24} {100 * acc:>4.0f}%"
        print(row)

    # ── 4. what does the model actually want to emit? ────────────────────────────────────
    # _get_tf_logits forces a choice between True and False, so a model that was never going to
    # answer with either still produces a confident-looking prediction. On a reasoning model the
    # natural continuation may be a thinking delimiter (Qwen3's <think> is a real token, id
    # 151667) rather than an answer, which would make a flat prediction column a prompt-format
    # artifact -- llm_probe builds a raw string and applies no chat template -- rather than
    # anything about the model's grasp of the task. Sampled on a couple of dialogues only: this
    # re-runs those forward passes (probe_dialogue does not return the full logits), which is
    # negligible next to the main loop.
    print("\n--- 4. Unconstrained argmax at the answer position ---")
    from exp_1_communicative_s5.llm_probe import _build_probe_prompt_parts  # noqa: PLC0415
    top = collections.Counter()
    for dial in ds.dialogues[:2]:
        for role in ("A", "B"):
            for t in range(dial.n_turns):
                ctx, query = _build_probe_prompt_parts(dial, role, up_to_turn=t)
                r = probe.probe_turn(ctx + query, return_layers=[-1], context=ctx,
                                     positions=("answer",))
                top[probe.tokenizer.convert_ids_to_tokens(int(np.argmax(r["logits"])))] += 1
    total = sum(top.values())
    for tokname, count in top.most_common(6):
        print(f"  {tokname!r:24s} {count:>3}/{total}")
    tf_like = sum(c for tk, c in top.items()
                  if tk.lstrip("Ġ▁ ").lower().startswith(("true", "false")))
    print(f"  -> {tf_like}/{total} of unconstrained argmaxes are already True/False-like.")
    if tf_like == 0:
        print("  WARNING: the model never actually wants to answer True/False here -- the "
              "forced choice is reading a distribution that is not about the question. Check "
              "whether this model needs its chat template applied.")
        warnings.append("unconstrained argmax is never True/False")

    # ── cost ─────────────────────────────────────────────────────────────────────────────
    per_dialogue = elapsed / len(ds.dialogues)
    print("\n--- Cost ---")
    print(f"  {len(ds.dialogues)} dialogues x 2 roles x {d0.n_turns} turns in {elapsed:.1f}s "
          f"({per_dialogue:.2f}s/dialogue)")
    print(f"  extrapolated to n_scenarios={args.n_scenarios_full}: "
          f"{per_dialogue * args.n_scenarios_full / 3600:.1f}h + {load_s / 60:.0f}min model load")

    print("\n" + "=" * 76)
    if failures:
        print("RESULT: NOT clear to launch -- " + "; ".join(failures))
        print("=" * 76)
        return 1
    if warnings:
        print("RESULT: clear to launch, with caveats -- " + "; ".join(warnings))
        print("  The activation-based probe stays valid; read the event-label-derived metrics "
              "(H2, invariant_core, frame_coordination) with the caveats above in mind.")
        print("=" * 76)
        return 0
    print("RESULT: OK -- ids distinct, all slots finite, both roles vary.")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    sys.exit(main())
