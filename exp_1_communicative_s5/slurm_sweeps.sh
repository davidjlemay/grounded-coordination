#!/bin/bash
#SBATCH --job-name=wpb-sweeps
#SBATCH --partition=long-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-12

# WP-B (rebuttal plan E1 / E6-gamma / E8): one array task per run directory.
#
#   RUN_DIRS=exp_1_communicative_s5/wpb_run_dirs.txt OUT_ROOT=$SCRATCH/rebuttal/wpb \
#   REF_CENTERED_MAP=<file> sbatch exp_1_communicative_s5/slurm_sweeps.sh
#
# Measured cost: the full-rank SVDs (pca_filter) dominate, not the 500 permutations. On a real
# 8000 x 3584 run (gemma-2-9b) one SVD is ~55 s at 2 contended laptop threads; permutations are
# 2-70 ms each even at the 0.99 k. Expect ~10-30 min per model for E1, roughly +25-45 min for E8.
#
# RUN_DIRS: text file, one archived run directory per line (blank lines and #comments ignored).
#   Set --array=0-(N-1) to match its line count (default 0-12 = the 13 plan §2 runs).
# OUT_ROOT: outputs go to $OUT_ROOT/<basename of run dir>/sweeps.json (never into the run dir).
# LAYERS_SWEEP_MODELS: space-separated substrings; runs whose directory name matches one get the E8
#   centered per-layer sweep too (default: the two the plan names, Qwen2.5-32B and Qwen2.5-72B).
#   Set to "ALL" to sweep layers on every run.
#
# With N_PERMS=500 each task passes --check_reference: the 0.95 final-layer rows must reproduce the
# stored analysis.json / analysis_centered.json `metrics`, else the task exits nonzero (sweeps.json
# is still written). Qwen2.5-72B's run dir has no analysis_centered.json (it lives in $SCRATCH);
# pass it via REF_CENTERED_MAP (below) or that task runs without the check. Its run dir is
# final-layer only, so E8 finds no per-layer files there and emits final-layer rows only.

set -eo pipefail
mkdir -p logs

module load python/3.10
cd "${SLURM_SUBMIT_DIR:-$HOME/DeepEpistemics/AgentAlignment}"  # run from wherever sbatch was called (e.g. a worktree)
source venv_12.4.1/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

RUN_DIRS="${RUN_DIRS:?set RUN_DIRS to a file listing run directories, one per line}"
OUT_ROOT="${OUT_ROOT:?set OUT_ROOT to an output root (e.g. \$SCRATCH/rebuttal/wpb)}"
N_PERMS="${N_PERMS:-500}"
N_BOOT="${N_BOOT:-20}"
LAYERS_SWEEP_MODELS="${LAYERS_SWEEP_MODELS:-Qwen2.5-32B Qwen2.5-72B}"

mapfile -t DIRS < <(grep -v '^\s*#' "$RUN_DIRS" | grep -v '^\s*$')
IDX="${SLURM_ARRAY_TASK_ID:-0}"
if [ "$IDX" -ge "${#DIRS[@]}" ]; then
    echo "Array index $IDX >= ${#DIRS[@]} run dirs; nothing to do."; exit 0
fi
RUN_DIR="$(eval echo "${DIRS[$IDX]}")"   # expands $ARCHIVE / $SCRATCH written in the list file
NAME="$(basename "$RUN_DIR")"
OUT_DIR="$OUT_ROOT/$NAME"
mkdir -p "$OUT_DIR"

echo "========================================================================"
echo "WP-B sweeps  task=$IDX  run=$RUN_DIR"
echo "out=$OUT_DIR  n_perms=$N_PERMS  n_boot=$N_BOOT  start=$(date)  node=$SLURMD_NODENAME"
echo "git: $(git rev-parse HEAD)"
echo "========================================================================"

LAYER_FLAG=""
for pat in $LAYERS_SWEEP_MODELS; do
    if [ "$pat" = "ALL" ] || [[ "$NAME" == *"$pat"* ]]; then LAYER_FLAG="--layers_sweep"; fi
done

# Reference JSONs for --check_reference: the run dir's own, except where REF_CENTERED_MAP names
# a separate centered JSON (Qwen2.5-72B's lives in $SCRATCH). REF_CENTERED_MAP: optional file of
# "<run dir basename> <path to analysis_centered.json>" lines.
REF_ARGS=""
if [ -n "${REF_CENTERED_MAP:-}" ] && [ -f "$REF_CENTERED_MAP" ]; then
    REF_C="$(awk -v n="$NAME" '$1 == n {print $2}' "$REF_CENTERED_MAP")"
    [ -n "$REF_C" ] && REF_ARGS="--reference_centered $REF_C"
fi
CHECK_FLAG=""
if [ "$N_PERMS" = "500" ]; then
    if [ -f "$RUN_DIR/analysis_centered.json" ] || [ -n "$REF_ARGS" ]; then
        CHECK_FLAG="--check_reference"
    else
        echo "WARNING: no centered reference JSON for $NAME; running without --check_reference."
    fi
fi

# One pass: E1 + E6-gamma (+ E8 where requested). --check_reference exits nonzero on mismatch
# after writing sweeps.json, so a failed reproduction is visible in sacct and in the JSON.
python -m exp_1_communicative_s5.run_sweeps --results_dir "$RUN_DIR" --out_dir "$OUT_DIR" \
    --thresholds 0.90 0.95 0.99 --n_perms "$N_PERMS" --seed 0 --n_boot "$N_BOOT" \
    $LAYER_FLAG $CHECK_FLAG $REF_ARGS

echo "Done at $(date): $OUT_DIR/sweeps.json"
