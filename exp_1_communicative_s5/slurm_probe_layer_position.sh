#!/bin/bash
#SBATCH --job-name=grounded-other-probe
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=logs/grounded_other_probe_%j.out
#SBATCH --error=logs/grounded_other_probe_%j.err

# Deliberately no --gres=gpu: this step is CPU-only (probe_layer_position.py fits logistic
# regressions on already-saved activations, no model inference). Runs as a SEPARATE job from
# slurm_mila.sh specifically so it doesn't hold a GPU node idle for its ~tens-of-minutes CPU
# runtime -- normally auto-submitted from slurm_mila.sh's save_outputs() trap once run_
# experiment.py's outputs are safely copied to $OUTPUT_DIR, but can also be run standalone
# against any completed results directory:
#   OUTPUT_DIR=/path/to/results sbatch exp_1_communicative_s5/slurm_probe_layer_position.sh
# --partition=main is a guess at Mila's general/CPU-friendly partition -- override with
# `sbatch --partition=<name> ...` (or PROBE_PARTITION when submitting via slurm_mila.sh) if
# Mila's actual CPU-only partition is named differently.

set -eo pipefail

echo "========================================================================"
echo "Grounded Other-Models — layer/position probing diagnostic"
echo "========================================================================"
echo "Job started at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"

mkdir -p logs

# This job is normally auto-submitted (sbatch, default --export=ALL) from inside slurm_mila.sh's
# save_outputs() trap while that GPU job's own environment -- including its already-loaded
# anaconda/3 -- is still active, so this new job inherits it. Lmod then refuses "module load
# anaconda/3" here with "Cannot load module 'anaconda/3' because these module(s) are loaded:
# python" (observed on jobs 10898149/10898210/10899403, all three second-cluster-on-Mila reruns
# submitted 2026-09-23 -- gemma-2-27b, Mistral-Small-24B, Qwen2.5-32B all lost their probe step
# to this alone). module purge clears whatever Lmod state was inherited before loading fresh.
module purge
module load anaconda/3
conda activate venv

echo "Python: $(python --version)"

# ── Configurable via env vars before sbatch ──────────────────────────────────
OUTPUT_DIR="${OUTPUT_DIR:?ERROR: set OUTPUT_DIR to a completed run_experiment.py results directory}"
N_JOBS="${N_JOBS:-$SLURM_CPUS_PER_TASK}"
N_PERMS="${N_PERMS:-200}"
PCA_BATCH_SIZE="${PCA_BATCH_SIZE:-1000}"

echo "Results dir:    $OUTPUT_DIR"
echo "n_jobs:         $N_JOBS"
echo "n_perms:        $N_PERMS"
echo "pca_batch_size: $PCA_BATCH_SIZE"
echo "========================================================================"

# Run directly against $OUTPUT_DIR (typically $SCRATCH) -- no local-node copy needed here.
# Unlike run_experiment.py's model-weight loading, this step's I/O (mmap-read activation .npy
# files in batches) is modest and doesn't benefit enough from local scratch to justify the
# copy-in/copy-out complexity that pattern adds elsewhere in this project.
#
# Deliberately NOT `cd "$SLURM_SUBMIT_DIR"` here: SLURM_SUBMIT_DIR is the directory the
# submitting shell's cwd was AT SUBMISSION TIME, independent of --chdir -- when slurm_mila.sh
# auto-submits this job from its save_outputs() trap, that shell's cwd is its own (ephemeral,
# already-deleted-by-the-time-this-runs) $SLURM_TMPDIR, not the project root, so `cd
# "$SLURM_SUBMIT_DIR"` here would fail under `set -eo pipefail`. --chdir (passed explicitly by
# the caller when auto-submitting, or defaulted by sbatch to the invoking shell's cwd when run
# manually from the project root per the usage note above) already puts this job's own working
# directory in the right place before the script starts -- no cd needed.

echo ""
echo "=== Running probe_layer_position.py ==="
python -m exp_1_communicative_s5.probe_layer_position \
    --results_dir "$OUTPUT_DIR" \
    --n_jobs "$N_JOBS" \
    --n_perms "$N_PERMS" \
    --pca_batch_size "$PCA_BATCH_SIZE"

echo ""
echo "========================================================================"
echo "Job completed at: $(date)"
echo "Results: $OUTPUT_DIR/layer_position_probe.json"
echo "========================================================================"
