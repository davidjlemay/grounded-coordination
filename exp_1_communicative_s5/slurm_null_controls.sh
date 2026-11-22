#!/bin/bash
#SBATCH --job-name=null-controls
#SBATCH --partition=long-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
#
# WP-A (E3/E4): turn-/surface-matched PR nulls + branch contrast, one array task per model.
# CPU only. See docs/iclr2027/REBUTTAL_EXPERIMENT_PLAN.md (WP-A).
#
# RUN_DIRS is a text file, one run per line:
#     <run_dir> [<analysis_centered.json>]
# The optional second column is the reference for --check_reference (defaults to
# <run_dir>/analysis_centered.json if that exists). Use it for Qwen2.5-72B, whose centered
# analysis lives in $SCRATCH rather than in the archived run dir. Blank lines and # comments are
# skipped. Put Qwen2.5-32B first: its task doubles as the z = 3.24 reproduction check.
#
# Submit from ~/DeepEpistemics/AgentAlignment:
#   N=$(grep -cv '^\s*\(#\|$\)' run_dirs.txt)
#   RUN_DIRS=$PWD/run_dirs.txt sbatch --array=0-$((N-1)) exp_1_communicative_s5/slurm_null_controls.sh
#
# Outputs: $OUT_ROOT/<basename(run_dir)>/null_controls.json (OUT_ROOT defaults to
# $SCRATCH/grounded_other/null_controls). Run directories are never written to.
# Exit status 2 from the Python step = reference check mismatch (row null / PR / k differ from
# the stored analysis by more than 1e-6); the job stops after the check in that case and writes
# null_controls_REFERENCE_FAIL.json instead.

set -eo pipefail

RUN_DIRS="${RUN_DIRS:?ERROR: set RUN_DIRS to a text file listing run directories}"
OUT_ROOT="${OUT_ROOT:-$SCRATCH/grounded_other/null_controls}"
N_PERMS="${N_PERMS:-500}"
SEED="${SEED:-0}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

module purge
module load python/3.10
cd "${SLURM_SUBMIT_DIR:-$HOME/DeepEpistemics/AgentAlignment}"  # run from wherever sbatch was called (e.g. a worktree)
source venv_12.4.1/bin/activate
mkdir -p logs

# One BLAS pool sized to the allocation (the permutation loop is sequential; numpy threads it).
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

LINE=$(grep -v '^\s*\(#\|$\)' "$RUN_DIRS" | sed -n "$((TASK_ID + 1))p")
if [ -z "$LINE" ]; then
    echo "ERROR: no line $TASK_ID in $RUN_DIRS"; exit 1
fi
read -r RUN_DIR REF <<< "$LINE"
if [ -z "$REF" ] && [ -f "$RUN_DIR/analysis_centered.json" ]; then
    REF="$RUN_DIR/analysis_centered.json"
fi
OUT_DIR="$OUT_ROOT/$(basename "$RUN_DIR")"

echo "========================================================================"
echo "WP-A null controls  job=$SLURM_ARRAY_JOB_ID task=$TASK_ID node=$SLURMD_NODENAME"
echo "run_dir=$RUN_DIR"
echo "reference=${REF:-<none>}"
echo "out_dir=$OUT_DIR  n_perms=$N_PERMS seed=$SEED threads=$OMP_NUM_THREADS"
echo "git: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "start: $(date)"
echo "========================================================================"

# REF_TOL: absolute tolerance for the reproduction check. The stored analyses were computed on GPU
# nodes; float32 PCA eigenvalues recomputed on CPU nodes (different BLAS) differ by ~1e-6 in PR
# (e.g. Qwen2.5-32B 1.7e-6, gemma-2-9b 4.1e-6, null stats ~1e-8), i.e. ~1e-5 in z. 1e-4 still
# catches any real estimator change, which moves PR by >= 1e-3.
REF_TOL="${REF_TOL:-1e-4}"
ARGS=(--results_dir "$RUN_DIR" --out_dir "$OUT_DIR" --n_perms "$N_PERMS" --seed "$SEED" --ref_tol "$REF_TOL")
# NO_REF=1 skips the reproduction check (needed when EXTRA_ARGS changes the configuration, e.g.
# --pca_threshold 0.90, which the stored 0.95 analysis cannot reproduce).
if [ -n "$REF" ] && [ "${NO_REF:-0}" != "1" ]; then
    ARGS+=(--check_reference "$REF")
fi
# EXTRA_ARGS: further run_null_controls.py options, word-split, e.g.
#   EXTRA_ARGS="--pca_threshold 0.90 --nulls row turn --r_F compute --skip_branch_contrast"
if [ -n "${EXTRA_ARGS:-}" ]; then
    read -r -a _EXTRA <<< "$EXTRA_ARGS"
    ARGS+=("${_EXTRA[@]}")
fi

python -m exp_1_communicative_s5.run_null_controls "${ARGS[@]}"

echo "end: $(date)"
