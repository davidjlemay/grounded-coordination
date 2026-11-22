#!/bin/bash
#SBATCH --job-name=rebuttal-smoke-cpu
#SBATCH --partition=long-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#
# Smoke tests for WP-A/B/C/D (docs/iclr2027/REBUTTAL_EXPERIMENT_PLAN.md) on real archived runs.
# Reference checks (must reproduce the stored analysis exactly) run at n_perms=500; everything
# else at n_perms=20. Each step runs even if an earlier one fails; a summary of exit codes is
# printed at the end and written to $OUT/status.txt. Archived run dirs are read-only inputs.
#
# Submit from ~/DeepEpistemics_rebuttal/AgentAlignment:  sbatch exp_1_communicative_s5/slurm_rebuttal_smoke_cpu.sh

set -o pipefail
module load python/3.10
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
source venv_12.4.1/bin/activate
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME, started $(date), git $(git rev-parse --short HEAD)"

EXP=$ARCHIVE/grounded_other/exp1
G2B=$EXP/google_gemma-2-2b-it_10917860
Q3B=$EXP/Qwen_Qwen2.5-3B-Instruct_10917855
OUT=$SCRATCH/grounded_other/rebuttal_smoke/cpu_$SLURM_JOB_ID
mkdir -p "$OUT"
: > "$OUT/status.txt"

step() {  # step <name> <command...>
    local name=$1; shift
    echo; echo "=== [$name] $(date +%T) ==="; echo "+ $*"
    local t0=$SECONDS
    "$@"; local rc=$?
    echo "=== [$name] exit=$rc  $((SECONDS - t0))s ==="
    echo "$name exit=$rc $((SECONDS - t0))s" >> "$OUT/status.txt"
}

# WP-A: row null must reproduce the stored centered null exactly; then all four nulls + branch contrast.
step wpa_reference python -m exp_1_communicative_s5.run_null_controls --results_dir "$G2B" \
    --out_dir "$OUT/wpa_ref" --nulls row --n_perms 500 --n_boot 50 --check_reference "$G2B/analysis_centered.json"
step wpa_all_nulls python -m exp_1_communicative_s5.run_null_controls --results_dir "$G2B" \
    --out_dir "$OUT/wpa" --n_perms 20 --n_boot 200

# WP-B: 0.95 must reproduce stored pooled + centered metrics; then the sweep and the layer sweep.
step wpb_reference python -m exp_1_communicative_s5.run_sweeps --results_dir "$G2B" \
    --out_dir "$OUT/wpb_ref" --thresholds 0.95 --n_perms 500 --check_reference
step wpb_sweep python -m exp_1_communicative_s5.run_sweeps --results_dir "$G2B" \
    --out_dir "$OUT/wpb" --n_perms 20
step wpb_layers python -m exp_1_communicative_s5.run_sweeps --results_dir "$G2B" \
    --out_dir "$OUT/wpb_layers" --layers_sweep --skip_final --configs centered --thresholds 0.95 --n_perms 20

# WP-C: I/O split diagnostics.
step wpc_io_split python -m exp_1_communicative_s5.run_io_split --results_dir "$G2B" \
    --out_dir "$OUT/wpc" --n_perms 20 --n_haar 1000

# WP-D: diagonal must reproduce the single-model centered z; then a real cross-model pair.
step wpd_diagonal_reference python -m exp_1_communicative_s5.run_cross_model --dir_X "$G2B" --dir_Y "$G2B" \
    --name_X gemma-2-2b --name_Y gemma-2-2b --out_dir "$OUT/wpd_diag" --n_perms 500 --check_reference
step wpd_cross_pair python -m exp_1_communicative_s5.run_cross_model --dir_X "$G2B" --dir_Y "$Q3B" \
    --name_X gemma-2-2b --name_Y Qwen2.5-3B --out_dir "$OUT/wpd_cross" --n_perms 20

echo; echo "=== SUMMARY ($OUT/status.txt) ==="; cat "$OUT/status.txt"
echo "Finished $(date)"
