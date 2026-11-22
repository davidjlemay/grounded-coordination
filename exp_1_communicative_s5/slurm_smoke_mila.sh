#!/bin/bash
#SBATCH --job-name=grounded-other-smoke
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:rtx8000:8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --output=logs/smoke_%j.out
#SBATCH --error=logs/smoke_%j.err

# Short GPU job for exp_1_communicative_s5/smoke_test_model.py -- the pre-flight check that
# decides whether a full run_experiment.py allocation is worth submitting. Read-only: loads a
# model and a dialogue JSONL, writes nothing but this job's own log.
#
# Mila counterpart of the second cluster's slurm_smoke_qwen2.5_32b.sh (see
# notes/qwen2.5_32b_second_cluster_replication.md), and generalized rather than pinned to one
# model -- unlike that script, this one is meant to be reused across the Qwen2.5-3B/14B
# unconstrained-argmax check (notes/probe_fix_followup_plan.md) and the incoming smaller Mistral
# checkpoints. Same env block as slurm_mila.sh: partition=main (this is a <1h job, not "long"),
# module load anaconda/3, conda activate venv, $SCRATCH for the HF cache.
#
# Staging vs. slurm_mila.sh: sbatch always runs the script body on the allocated COMPUTE node
# regardless of staging -- that's not what slurm_mila.sh's copy-to-$SLURM_TMPDIR is protecting
# against. What it IS protecting against is run_experiment.py's heavy write I/O (thousands of
# activation .npy files) landing on network-mounted project storage instead of node-local disk.
# smoke_test_model.py writes nothing to disk (verified: no open/.save/.write calls in the file)
# and its only dependency chain (dataset.py, llm_probe.py -> dialogue_generator.py) needs no
# utils/ or gen.py -- so there's no output to stage back, and nothing beyond
# exp_1_communicative_s5 itself for the Python import path. Still copy that one directory to
# $SLURM_TMPDIR so imports resolve off node-local disk rather than network storage on every
# module load. INPUT_JSONL is deliberately NOT read from that copy -- it's resolved to an
# absolute path pointing at $SLURM_SUBMIT_DIR below and read straight from there, since
# DialogueDataset stops after n_dialogues lines regardless of file location; a few KB over
# network storage isn't worth special-casing "is this path inside the copied tree or not."
#
# Usage, from the AgentAlignment project root:
#   sbatch exp_1_communicative_s5/slurm_smoke_mila.sh
#   MODEL_ID=Qwen/Qwen2.5-14B-Instruct sbatch exp_1_communicative_s5/slurm_smoke_mila.sh
#   MODEL_ID=mistralai/Ministral-8B-Instruct-2410 N_DIALOGUES=16 sbatch exp_1_communicative_s5/slurm_smoke_mila.sh
#   MODEL_ID=Qwen/Qwen3-8B APPLY_CHAT_TEMPLATE=--apply_chat_template ENABLE_THINKING="--enable_thinking true" \
#       sbatch exp_1_communicative_s5/slurm_smoke_mila.sh

set -eo pipefail

echo "========================================================================"
echo "Grounded Other-Models — model smoke test"
echo "========================================================================"
echo "Started:  $(date)"
echo "Job ID:   $SLURM_JOB_ID"
echo "Node:     $SLURMD_NODENAME"

mkdir -p logs

module load python/3.10
module load cuda/12.4.1

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$SCRATCH/.cache/huggingface}"

source venv_12.4.1/bin/activate

# ── Configurable via env vars before sbatch ──────────────────────────────────
MODEL_ID="${MODEL_ID:?ERROR: set MODEL_ID, e.g. MODEL_ID=Qwen/Qwen2.5-14B-Instruct sbatch ...}"
INPUT_JSONL="${INPUT_JSONL:-exp_1_communicative_s5/data/mirror_task_dialogues_asymmetric_n2000.jsonl}"
N_DIALOGUES="${N_DIALOGUES:-8}"
DTYPE="${DTYPE:-bf16}"
LOAD_4BIT="${LOAD_4BIT:-}"   # set to "--load_4bit" if no big-memory GPU is free
N_SCENARIOS_FULL="${N_SCENARIOS_FULL:-2000}"
APPLY_CHAT_TEMPLATE="${APPLY_CHAT_TEMPLATE:-}"   # set to "--apply_chat_template" for reasoning models (Qwen3)
ENABLE_THINKING="${ENABLE_THINKING:-}"           # set to "--enable_thinking true" or "--enable_thinking false"

# Resolve INPUT_JSONL to an absolute path BEFORE staging/cd -- both the default (inside
# exp_1_communicative_s5/data/, which the cp below brings along) and a custom path outside the
# package need to still resolve once the working directory moves to $SLURM_TMPDIR.
case "$INPUT_JSONL" in
    /*) ;;  # already absolute
    *) INPUT_JSONL="$SLURM_SUBMIT_DIR/$INPUT_JSONL" ;;
esac

echo ""
echo "Python:    $(python --version)"
echo "PyTorch:   $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA:      $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU:       $(python -c 'import torch; print(torch.cuda.get_device_name() if torch.cuda.is_available() else "No GPU")')"
echo ""
echo "Model:     $MODEL_ID"
echo "Data:      $INPUT_JSONL"
echo "Dialogues: $N_DIALOGUES"
echo "Dtype:     $DTYPE"
echo "HF_HOME:   $HF_HOME"
echo "========================================================================"

# ── Copy code to local node storage ──────────────────────────────────────────
# Only exp_1_communicative_s5 -- smoke_test_model.py's whole import chain (dataset.py,
# llm_probe.py -> dialogue_generator.py) needs nothing from utils/ or gen.py. No outputs/ dir
# and no save-back trap: the script writes nothing to disk (see the note above main()).
echo "Copying code to local storage..."
cp -r "$SLURM_SUBMIT_DIR/exp_1_communicative_s5" "$SLURM_TMPDIR/"
cd "$SLURM_TMPDIR"

echo ""
python -m exp_1_communicative_s5.smoke_test_model \
    --model_id "$MODEL_ID" \
    --input_jsonl "$INPUT_JSONL" \
    --n_dialogues "$N_DIALOGUES" \
    --dtype "$DTYPE" \
    --n_scenarios_full "$N_SCENARIOS_FULL" \
    $LOAD_4BIT \
    $APPLY_CHAT_TEMPLATE \
    $ENABLE_THINKING
status=$?

echo ""
echo "========================================================================"
echo "Finished: $(date)  (smoke_test_model.py exit code $status)"
echo "  0 = clear to submit the full run (see slurm_mila.sh); 1 = read the FAIL lines above first."
echo "========================================================================"
exit $status
