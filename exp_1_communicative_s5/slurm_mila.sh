#!/bin/bash
#SBATCH --job-name=grounded-other-llm
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:rtx8000:8
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --output=logs/grounded_other_%j.out
#SBATCH --error=logs/grounded_other_%j.err

# Stop at the first failing command (e.g. run_experiment.py crashing) instead of cascading
# into evaluate.py with a confusing downstream FileNotFoundError. -u is deliberately omitted:
# module/conda activation scripts on Mila commonly reference unset variables internally.
set -eo pipefail

echo "========================================================================"
echo "Grounded Other-Models — LLM alignment probing (exp_1)"
echo "========================================================================"
echo "Job started at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"

mkdir -p logs

# Load modules (Mila cluster)
module load python/3.10
module load cuda/12.4.1

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$SCRATCH/.cache/huggingface}"

source venv_12.4.1/bin/activate

echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA:    $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU:     $(python -c 'import torch; print(torch.cuda.get_device_name() if torch.cuda.is_available() else "No GPU")')"

# ── Configurable via env vars before sbatch ──────────────────────────────────
MODEL_ID="${MODEL_ID:-google/gemma-2-2b-it}"
# INPUT_JSONL must be a pre-generated MultiTurnDialogue JSONL produced offline
# by dialogue_generator.generate_cooperative_dataset() or
# mirror_task_generator.generate_dataset() before submitting this job.
INPUT_JSONL="${INPUT_JSONL:?ERROR: set INPUT_JSONL to a pre-generated dialogue JSONL}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRATCH/grounded_other/exp1/$(echo $MODEL_ID | tr '/' '_')_$SLURM_JOB_ID}"
N_SCENARIOS="${N_SCENARIOS:-200}"
LOAD_4BIT="${LOAD_4BIT:-}"   # set to "--load_4bit" for large models
APPLY_CHAT_TEMPLATE="${APPLY_CHAT_TEMPLATE:-}"   # set to "--apply_chat_template" for reasoning models (Qwen3)
ENABLE_THINKING="${ENABLE_THINKING:-}"           # set to "--enable_thinking true" or "--enable_thinking false"
# bf16 default; if the job dies with "triu_tril_cuda_template not implemented for 'BFloat16'"
# (a torch<2.1 CUDA kernel gap, not a code bug), resubmit with DTYPE=fp32. Avoid fp16 for Gemma2.
DTYPE="${DTYPE:-bf16}"
# "answer" (last token, where the model emits True/False) + "context_end" (last token of the
# dialogue context, before the yes/no query is appended) -- both come from the same forward
# pass, no extra GPU cost. See notes/v2_mirror_task_h1_h2_diagnosis.md for why: the answer-
# position read-out was found to be content-insensitive on some models, so context_end lets an
# offline probe check whether the disambiguating content is represented internally regardless.
PROBE_POSITIONS="${PROBE_POSITIONS:-answer context_end}"
# Passed through to the auto-submitted follow-up probing job (slurm_probe_layer_position.sh),
# not used by this job itself -- see save_outputs() below.
PROBE_N_JOBS="${PROBE_N_JOBS:-8}"
PROBE_N_PERMS="${PROBE_N_PERMS:-200}"
PROBE_PCA_BATCH_SIZE="${PROBE_PCA_BATCH_SIZE:-1000}"
PROBE_MEM="${PROBE_MEM:-32G}"
PROBE_PARTITION="${PROBE_PARTITION:-main}"  # Mila CPU-only partition; adjust if this isn't right

echo "Model:    $MODEL_ID"
echo "Data:     $INPUT_JSONL"
echo "Output:   $OUTPUT_DIR"
echo "Dtype:    $DTYPE"
echo "Positions: $PROBE_POSITIONS"
echo "========================================================================"

# ── Copy code and data to local node storage ─────────────────────────────────
# Submit from AgentAlignment/ (project root); SLURM_SUBMIT_DIR points there.
echo "Copying files to local storage..."
cp -r "$SLURM_SUBMIT_DIR/gen.py" \
      "$SLURM_SUBMIT_DIR/utils" \
      "$SLURM_SUBMIT_DIR/exp_1_communicative_s5" \
      "$SLURM_TMPDIR/"

cd "$SLURM_TMPDIR"
mkdir -p outputs logs data

# ── Always save whatever outputs/ exists back to $OUTPUT_DIR, on ANY exit ────────────────────
# A crash anywhere after run_experiment.py (e.g. evaluate.py hitting an assumption violation on
# the real data) must not lose the GPU inference that already completed and was written to
# outputs/ -- that's the expensive, non-reproducible part of the job, and $SLURM_TMPDIR is wiped
# when the job ends. This replaces a separate "copy results back" step at the very end of the
# script (which `set -eo pipefail` would never have reached on failure) with a trap that fires
# on normal completion, a `set -e` abort, or a signal alike, so there's exactly one code path
# responsible for getting outputs/ off ephemeral node storage.
save_outputs() {
    local exit_code=$?
    set +e  # don't let a failure in this handler mask or re-trigger on top of the original error
    mkdir -p "$OUTPUT_DIR"
    if cp -r outputs/. "$OUTPUT_DIR/"; then
        copy_status="ok"
    else
        copy_status="COPY FAILED -- check disk space / permissions on $OUTPUT_DIR"
    fi
    # Auto-submit the CPU-only probing job once the activations/events it needs are safely on
    # $OUTPUT_DIR -- independent of this job's own exit_code, since run_experiment.py (which
    # writes everything the probe needs) can succeed even if a later step (evaluate.py,
    # analyze_agreement_conditioned_frame.py) fails; matches this script's existing "don't lose
    # a usable partial result" philosophy elsewhere. Submitted here, not as a --dependency
    # chain, since the copy above already completed synchronously -- $OUTPUT_DIR's files are
    # already in place, no need to wait on this job to fully exit first.
    probe_submit_status="skipped (no results.json/events.jsonl in $OUTPUT_DIR)"
    if [ "$copy_status" = "ok" ] && [ -f "$OUTPUT_DIR/results.json" ] && [ -f "$OUTPUT_DIR/events.jsonl" ]; then
        # --chdir explicitly: without it, sbatch defaults the new job's working directory (and
        # hence its logs/%j.out) to wherever sbatch is invoked FROM -- here, that's this job's
        # own $SLURM_TMPDIR (we cd'd there earlier), which is ephemeral and gets wiped once this
        # job exits, before the new job even starts. Must be $SLURM_SUBMIT_DIR (persistent
        # project root), not implicit.
        if OUTPUT_DIR="$OUTPUT_DIR" N_JOBS="$PROBE_N_JOBS" N_PERMS="$PROBE_N_PERMS" \
           PCA_BATCH_SIZE="$PROBE_PCA_BATCH_SIZE" \
           sbatch --partition="$PROBE_PARTITION" --mem="$PROBE_MEM" --cpus-per-task="$PROBE_N_JOBS" \
               --chdir="$SLURM_SUBMIT_DIR" \
               "$SLURM_SUBMIT_DIR/exp_1_communicative_s5/slurm_probe_layer_position.sh"; then
            probe_submit_status="ok"
        else
            probe_submit_status="FAILED -- run manually: OUTPUT_DIR=$OUTPUT_DIR sbatch exp_1_communicative_s5/slurm_probe_layer_position.sh"
        fi
    fi

    echo ""
    echo "========================================================================"
    if [ "$exit_code" -eq 0 ]; then
        echo "Job completed at: $(date)"
    else
        echo "Job FAILED (exit code $exit_code) at: $(date) -- partial outputs saved"
    fi
    echo "Results: $OUTPUT_DIR  (copy: $copy_status)"
    echo "Probing job: $probe_submit_status"
    echo "========================================================================"
}
trap save_outputs EXIT

# Place dialogues at the cache path so run_experiment.py loads them directly
# without invoking the (HMM-only) generate_dataset() step.
cp "$INPUT_JSONL" outputs/dialogues.jsonl
cp "$INPUT_JSONL" "data/$(basename $INPUT_JSONL)"

# ── Run experiment ────────────────────────────────────────────────────────────
echo ""
echo "=== Running run_experiment.py ==="
python -m exp_1_communicative_s5.run_experiment \
    --model_id "$MODEL_ID" \
    --input_jsonl "data/$(basename $INPUT_JSONL)" \
    --output_dir outputs/ \
    --n_turns 3 \
    --n_agents_filter 2 3 4 \
    --probe_layers -1 -6 -12 -18 \
    --probe_positions $PROBE_POSITIONS \
    --n_scenarios "$N_SCENARIOS" \
    --seed 42 \
    --dtype "$DTYPE" \
    $LOAD_4BIT \
    $APPLY_CHAT_TEMPLATE \
    $ENABLE_THINKING

# ── Run offline analysis ──────────────────────────────────────────────────────
# Two configs, both post-hoc on the same saved activations (no extra GPU inference):
#   1. uncentered -- pooled PCA/Procrustes as before (analysis.json, analysis_plots.png, ...)
#   2. per-scenario centered -- removes each episode's own mean before PCA/Procrustes, so the
#      retained subspace reflects within-episode/turn variation instead of being dominated by
#      cross-scenario content variance (analysis_centered.json, analysis_plots_centered.png, ...)
#      See utils/grounding_estimator.py:center_by_scenario for the rationale.
echo ""
echo "=== Running evaluate.py (uncentered) ==="
python -m exp_1_communicative_s5.evaluate \
    --results_dir outputs/ \
    --plot

echo ""
echo "=== Running evaluate.py (per-scenario centered) ==="
python -m exp_1_communicative_s5.evaluate \
    --results_dir outputs/ \
    --plot \
    --center_by_scenario

# The layer/position probing-classifier diagnostic (probe_layer_position.py) does NOT run here
# -- it's CPU-only (reads activations already saved to disk, no GPU needed) but the CV +
# permutation-null work is nontrivial CPU time, and running it inside this job would hold the
# GPU node idle for the whole duration. See slurm_probe_layer_position.sh, auto-submitted below
# once outputs/ is safely copied to $OUTPUT_DIR, so it runs on a separate CPU-only allocation
# instead of occupying (and wasting) this one.

# evaluate.py's invariant-core analysis (utils/invariant_core.py) runs automatically inside
# both calls above -- splits by the same agree/disagree branch label as the H2 trajectory, no
# separate step needed. See "Invariant core: ..." in the log output / analysis*.json.

# ── Agreement-conditioned frame analysis (mirror_task_generator_v2 datasets only) ────────────
# analyze_agreement_conditioned_frame.py's mechanism/resolved/confident inference is tied to
# mirror_task_generator_v2's exact turn phrasing (scenario_id prefix "dfv2_") and now raises if
# pointed at a different generator's output; detect that up front and skip cleanly instead of
# aborting the whole job (set -eo pipefail) on datasets from a different source or generator.
IS_DFV2="$(python -c "
import json
with open('outputs/dialogues.jsonl') as f:
    sid = json.loads(f.readline()).get('scenario_id', '')
print('yes' if sid.startswith('dfv2_') else 'no')
")"
if [ "$IS_DFV2" = "yes" ]; then
    echo ""
    echo "=== Running analyze_agreement_conditioned_frame.py ==="
    python -m exp_1_communicative_s5.analyze_agreement_conditioned_frame \
        --results_dir outputs/ \
        || echo "WARNING: analyze_agreement_conditioned_frame.py failed; continuing."
else
    echo ""
    echo "Skipping analyze_agreement_conditioned_frame.py (dialogues.jsonl is not a mirror_task_generator_v2 dataset)."
fi

# Print summary. Reads the LOCAL copy (outputs/results.json, written by run_experiment.py) --
# not $OUTPUT_DIR -- since the copy-back now happens in the save_outputs EXIT trap, which hasn't
# run yet at this point in the script.
if [ -f outputs/results.json ]; then
    echo ""
    echo "=== RESULTS SUMMARY ==="
    python -c "
import json
with open('outputs/results.json') as f:
    r = json.load(f)
m = r.get('metrics_last_layer', {})
print(f'PR (last layer): {m.get(\"PR\", \"N/A\"):.4f}')
print(f'PR null mean:    {m.get(\"null_mean\", \"N/A\"):.4f}')
print(f'PR significant:  {m.get(\"pr_significant\", \"N/A\")}')
print(f'Event profile:   {r.get(\"event_profile\", {})}')
b = r.get('bootstrap', {})
print(f'EM bootstrap:    converged={b.get(\"converged\")}, iters={b.get(\"n_iters\")}')
"
fi
