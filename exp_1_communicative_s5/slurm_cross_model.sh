#!/bin/bash
#SBATCH --job-name=cross-model
#SBATCH --partition=long-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out

# WP-D (rebuttal E5): cross-model pairing, Director (xA_last) from model X x Follower (xB_last)
# from model Y, centered H1 test with row-shuffle and turn-matched nulls.
#
# Submit from ~/DeepEpistemics/AgentAlignment. Two steps:
#   1) the 25 ordered pairs as a job array (task i: X = line i // 5, Y = line i % 5):
#        JID=$(sbatch --parsable --array=0-24 exp_1_communicative_s5/slurm_cross_model.sh)
#   2) aggregation (no --array => this script aggregates; small resources suffice):
#        sbatch --dependency=afterany:$JID --cpus-per-task=2 --mem=8G --time=00:30:00 \
#               --partition=long-cpu exp_1_communicative_s5/slurm_cross_model.sh
#
# Env overrides: RUN_DIRS (text file, "dir [name [reference_json]]" per line),
# OUT_DIR, N_PERMS, SEED. Diagonal tasks (X == Y) run --check_reference against the stored
# analysis_centered.json and FAIL the task if PR/k/null_mean/null_std don't match to 1e-6.

set -eo pipefail
mkdir -p logs

module purge
module load python/3.10
source venv_12.4.1/bin/activate

RUN_DIRS="${RUN_DIRS:-exp_1_communicative_s5/cross_model_runs.txt}"
OUT_DIR="${OUT_DIR:-$SCRATCH/grounded_other/rebuttal/cross_model}"
N_PERMS="${N_PERMS:-500}"
SEED="${SEED:-0}"

# Keep BLAS on the allocated cores.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

echo "Job ${SLURM_JOB_ID} array=${SLURM_ARRAY_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-none} on ${SLURMD_NODENAME} at $(date)"
echo "Python: $(python --version) | RUN_DIRS=$RUN_DIRS | OUT_DIR=$OUT_DIR | n_perms=$N_PERMS seed=$SEED"

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    python -m exp_1_communicative_s5.run_cross_model \
        --run_dirs_file "$RUN_DIRS" \
        --pair_index "$SLURM_ARRAY_TASK_ID" \
        --out_dir "$OUT_DIR" \
        --n_perms "$N_PERMS" --seed "$SEED" \
        --check_reference
else
    python -m exp_1_communicative_s5.run_cross_model \
        --run_dirs_file "$RUN_DIRS" \
        --aggregate \
        --out_dir "$OUT_DIR"
    echo "Results: $OUT_DIR/cross_model.json, $OUT_DIR/cross_model_heatmap.png"
fi
echo "Done at $(date)"
