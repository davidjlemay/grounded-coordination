#!/bin/bash
#SBATCH --job-name=rebuttal-smoke-gpu
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#
# WP-F (narrator baseline) smoke test with Qwen2.5-0.5B-Instruct on 10 episodes, fp32.
# 1. Reference: the existing run_experiment.py on the same 10 episodes.
# 2. run_narrator.py with roles A, B, N.
# 3. Its A/B activations must equal the reference's (max abs diff <= 1e-4) -- proves the wrapper
#    did not change roles A/B's prompts. Prints one full narrator prompt for review.
# 4. analyze_narrator.py end to end (numbers meaningless at 40 rows).
#
# Submit from ~/DeepEpistemics_rebuttal/AgentAlignment:  sbatch exp_1_communicative_s5/slurm_rebuttal_smoke_gpu.sh

set -eo pipefail
module load python/3.10
module load cuda/12.4.1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$SCRATCH/.cache/huggingface}"
source venv_12.4.1/bin/activate
echo "Job $SLURM_JOB_ID on $SLURMD_NODENAME, started $(date), git $(git rev-parse --short HEAD)"
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name() if torch.cuda.is_available() else "")'

MODEL=Qwen/Qwen2.5-0.5B-Instruct
DATA=exp_1_communicative_s5/data/mirror_task_dialogues_asymmetric_n2000.jsonl
OUT=$SCRATCH/grounded_other/rebuttal_smoke/gpu_$SLURM_JOB_ID
REF=$OUT/reference; NAR=$OUT/narrator
mkdir -p "$REF" "$NAR"
cp "$DATA" "$REF/dialogues.jsonl"; cp "$DATA" "$NAR/dialogues.jsonl"   # loaded from cache, as in the paper runs
COMMON=(--input_jsonl "$DATA" --n_turns 3 --n_agents_filter 2 3 4 --probe_layers -1 -6 -12 -18
        --probe_positions answer context_end --n_scenarios 10 --seed 42 --dtype fp32)

echo; echo "=== reference run_experiment $(date +%T) ==="
python -m exp_1_communicative_s5.run_experiment --model_id $MODEL --output_dir "$REF" "${COMMON[@]}"

echo; echo "=== run_narrator roles A B N $(date +%T) ==="
python -m exp_1_communicative_s5.run_narrator --model_id $MODEL --output_dir "$NAR" --roles A B N "${COMMON[@]}"

echo; echo "=== A/B equality vs reference ==="
python - "$REF" "$NAR" <<'EOF'
import sys, glob, os
import numpy as np
ref, nar = sys.argv[1], sys.argv[2]
worst = 0.0
for f in sorted(glob.glob(os.path.join(ref, "x[AB]_*.npy"))):
    g = os.path.join(nar, os.path.basename(f))
    if not os.path.exists(g):
        print("MISSING in narrator output:", os.path.basename(f)); worst = float("inf"); continue
    a, b = np.load(f), np.load(g)
    d = float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")
    worst = max(worst, d)
    print(f"{os.path.basename(f):32s} shape {a.shape} vs {b.shape}  max|diff| = {d:.3e}")
xn = sorted(glob.glob(os.path.join(nar, "xN_*.npy")))
print("narrator arrays:", [os.path.basename(p) for p in xn][:4], "...", len(xn), "total;",
      "xN_last shape", np.load(os.path.join(nar, "xN_last.npy")).shape)
print("WORST max|diff| =", worst, "->", "PASS" if worst <= 1e-4 else "FAIL")
sys.exit(0 if worst <= 1e-4 else 3)
EOF

echo; echo "=== one full narrator prompt (episode 0, turn 2) ==="
python - "$NAR" <<'EOF'
import sys
from exp_1_communicative_s5 import run_narrator as rn
from exp_1_communicative_s5.dataset import DialogueDataset
d = DialogueDataset(sys.argv[1] + "/dialogues.jsonl").dialogues[0]
context, query = rn.build_prompt_parts(d, "N", 2)
print(context + query)
EOF

echo; echo "=== analyze_narrator end to end $(date +%T) ==="
python -m exp_1_communicative_s5.analyze_narrator --results_dir "$REF" --narrator_dir "$NAR" \
    --out_dir "$OUT/analysis" --n_perms 20 --n_boot 20
echo "Finished $(date)"
