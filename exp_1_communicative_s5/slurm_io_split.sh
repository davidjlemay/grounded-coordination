#!/bin/bash
#SBATCH --job-name=io-split
#SBATCH --partition=long-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.out

# WP-C (rebuttal E7 / E6-zeta): I/O split, zeta margin, probe-direction projection.
# CPU only. One array task per run directory (Qwen2.5-32B, Qwen2.5-72B by default).
#
# RUN_DIRS_FILE: text file, one run per line: "<run_dir> [<analysis_centered.json>]".
#   $ARCHIVE / $SCRATCH in a line are expanded. The optional second column points at the
#   centered analysis JSON to read frame_dim from (needed for 72B, whose centered outputs live in
#   $SCRATCH); without it, <run_dir>/analysis_centered.json is used, else frame_dim is recomputed.
#
# Usage (from ~/DeepEpistemics/AgentAlignment):
#   sbatch exp_1_communicative_s5/slurm_io_split.sh
#   RUN_DIRS_FILE=my_runs.txt OUT_ROOT=$SCRATCH/io_split sbatch --array=0-0 exp_1_communicative_s5/slurm_io_split.sh

set -eo pipefail
mkdir -p logs

module load python/3.10
source venv_12.4.1/bin/activate

RUN_DIRS_FILE="${RUN_DIRS_FILE:-exp_1_communicative_s5/run_dirs_io_split.txt}"
OUT_ROOT="${OUT_ROOT:-$SCRATCH/grounded_other/rebuttal/io_split}"
SEED="${SEED:-0}"
N_PERMS="${N_PERMS:-500}"
N_HAAR="${N_HAAR:-10000}"

mapfile -t LINES < <(grep -v '^\s*#' "$RUN_DIRS_FILE" | grep -v '^\s*$')
LINE="${LINES[$SLURM_ARRAY_TASK_ID]}"
if [ -z "$LINE" ]; then
    echo "No line $SLURM_ARRAY_TASK_ID in $RUN_DIRS_FILE"; exit 1
fi
LINE="${LINE//\$ARCHIVE/$ARCHIVE}"
LINE="${LINE//\$SCRATCH/$SCRATCH}"
read -r RUN_DIR ANALYSIS_JSON <<< "$LINE"

OUT_DIR="$OUT_ROOT/$(basename "$RUN_DIR")"
mkdir -p "$OUT_DIR"
EXTRA=()
if [ -n "$ANALYSIS_JSON" ]; then EXTRA+=(--analysis_json "$ANALYSIS_JSON"); fi

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "Job $SLURM_ARRAY_JOB_ID[$SLURM_ARRAY_TASK_ID] on $SLURMD_NODENAME at $(date)"
echo "RUN_DIR=$RUN_DIR  ANALYSIS_JSON=${ANALYSIS_JSON:-<default>}  OUT_DIR=$OUT_DIR"

python -m exp_1_communicative_s5.run_io_split \
    --results_dir "$RUN_DIR" --out_dir "$OUT_DIR" \
    --seed "$SEED" --n_perms "$N_PERMS" --n_haar "$N_HAAR" "${EXTRA[@]}"

echo "Done at $(date)"
