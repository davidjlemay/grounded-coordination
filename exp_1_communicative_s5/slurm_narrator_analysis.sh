#!/bin/bash
#SBATCH --job-name=narrator-analysis
#SBATCH --partition=main-cpu,long-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#
# Runs after the narrator extraction job (submit with --dependency=afterok:<narrator job>).
# NARR_JOB = that job's id. Three steps:
#   1. drift: new-code xA/xB (narrator job, roles A and B) vs the archived 2026-09-24 arrays
#   2. primary: D, F and N all from the narrator job (one code version); events from the archive
#   3. cross-check: archived D/F with the new N
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load python/3.10
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
source venv_12.4.1/bin/activate
echo "git: $(git rev-parse HEAD)  start: $(date)"

RUN=$ARCHIVE/grounded_other/exp1/Qwen_Qwen2.5-32B-Instruct_10921597
NAR=$SCRATCH/grounded_other/exp1/narrator_Qwen2.5-32B_${NARR_JOB:?set NARR_JOB}
OUT=$SCRATCH/grounded_other/rebuttal/wpf
STAGE=$OUT/stage_newcode_DF
mkdir -p "$STAGE"
ls "$NAR" | head -40

echo "=== 1. drift: new-code vs archived xA/xB ==="
python - "$RUN" "$NAR" <<'PY'
import sys, glob, os, numpy as np
run, nar = sys.argv[1], sys.argv[2]
for f in sorted(glob.glob(os.path.join(nar, "x[AB]_*.npy"))):
    g = os.path.join(run, os.path.basename(f))
    if not os.path.exists(g): print("no archived counterpart:", os.path.basename(f)); continue
    a, b = np.load(g), np.load(f)
    d = np.abs(a - b); scale = np.abs(a).mean()
    print(f"{os.path.basename(f):28s} max|d|={d.max():.3e} mean|d|={d.mean():.3e} mean|x|={scale:.3e} rel={d.mean()/scale:.2e}")
PY

# Staging dir for the primary analysis: archived events/dialogues/results + new-code xA/xB.
for f in events.jsonl events.npy dialogues.jsonl results.json; do ln -sfn "$RUN/$f" "$STAGE/$f"; done
for f in "$NAR"/x[AB]_*.npy; do ln -sfn "$f" "$STAGE/$(basename "$f")"; done

echo "=== 2. primary: D, F, N all from the narrator job ==="
python -m exp_1_communicative_s5.analyze_narrator --results_dir "$STAGE" --narrator_dir "$NAR" \
    --out_dir "$OUT/primary_newcode" --n_perms 500 --n_boot 200

echo "=== 3. cross-check: archived D/F with new N ==="
python -m exp_1_communicative_s5.analyze_narrator --results_dir "$RUN" --narrator_dir "$NAR" \
    --out_dir "$OUT/crosscheck_archivedDF" --n_perms 500 --n_boot 200
echo "done $(date)"
