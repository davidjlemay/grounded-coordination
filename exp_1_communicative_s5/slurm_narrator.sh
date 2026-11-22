#!/bin/bash
#SBATCH --job-name=narrator-qwen32b
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:rtx8000:2
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# WP-F (narrator baseline, G1): extract role N (Narrator) hidden states for Qwen2.5-32B on the
# paper's 2000-episode dialogue file, with the paper run's settings (bf16, layers -1/-6/-12/-18,
# positions answer + context_end, dialogues loaded from the outputs/dialogues.jsonl cache, no chat
# template). By default roles A, B and N are all extracted in this job (ROLES env var overrides): the
# archived Qwen2.5-32B run predates the 2026-09-28 batched-forward-pass change to llm_probe.py, so
# pairing new-code xN with old-code xA/xB would mix two code versions. Running all three gives a
# self-consistent triple, and the new xA/xB double as a drift check against the archived arrays.
#
# Submit from AgentAlignment/:   sbatch exp_1_communicative_s5/slurm_narrator.sh
# Then (CPU, after the job):
#   python -m exp_1_communicative_s5.analyze_narrator \
#       --results_dir $ARCHIVE/grounded_other/exp1/Qwen_Qwen2.5-32B-Instruct_10921597 \
#       --narrator_dir $SCRATCH/grounded_other/exp1/narrator_Qwen2.5-32B_<JOBID> \
#       --out_dir $SCRATCH/grounded_other/rebuttal/wp_f/Qwen2.5-32B
set -eo pipefail

echo "Job ${SLURM_JOB_ID} on ${SLURMD_NODENAME}, started $(date)"
mkdir -p logs

module load python/3.10
module load cuda/12.4.1

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TOKENIZERS_PARALLELISM=false
export HF_HOME="$SCRATCH/.cache/huggingface"
# No CUDA_VISIBLE_DEVICES override (slurm_mila.sh pins GPU 0): device_map="auto" must see both
# RTX8000s to shard the 32B model in bf16.

source venv_12.4.1/bin/activate
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "n_gpu", torch.cuda.device_count())'

MODEL_ID="Qwen/Qwen2.5-32B-Instruct"
INPUT_JSONL="exp_1_communicative_s5/data/mirror_task_dialogues_asymmetric_n2000.jsonl"
N_SCENARIOS=2000
ROLES="${ROLES:-A B N}"
OUTPUT_DIR="$SCRATCH/grounded_other/exp1/narrator_Qwen2.5-32B_${SLURM_JOB_ID}"

cp -r "$SLURM_SUBMIT_DIR/gen.py" "$SLURM_SUBMIT_DIR/utils" "$SLURM_SUBMIT_DIR/exp_1_communicative_s5" \
      "$SLURM_TMPDIR/"
cd "$SLURM_TMPDIR"
mkdir -p outputs data

# Copy whatever outputs/ holds back to $OUTPUT_DIR on any exit ($SLURM_TMPDIR is wiped).
save_outputs() {
    local exit_code=$?
    set +e
    mkdir -p "$OUTPUT_DIR"
    cp -r outputs/. "$OUTPUT_DIR/" && echo "Saved outputs to $OUTPUT_DIR" \
        || echo "COPY FAILED -> $OUTPUT_DIR"
    echo "Exit code $exit_code at $(date)"
}
trap save_outputs EXIT

# As in the paper runs: the dialogue file sits at the cache path, so it is loaded, not generated.
cp "$INPUT_JSONL" outputs/dialogues.jsonl
cp "$INPUT_JSONL" "data/$(basename "$INPUT_JSONL")"

python -m exp_1_communicative_s5.run_narrator \
    --model_id "$MODEL_ID" \
    --input_jsonl "data/$(basename "$INPUT_JSONL")" \
    --output_dir outputs/ \
    --roles $ROLES \
    --n_turns 3 \
    --n_agents_filter 2 3 4 \
    --probe_layers -1 -6 -12 -18 \
    --probe_positions answer context_end \
    --n_scenarios "$N_SCENARIOS" \
    --seed 42 \
    --dtype bf16
