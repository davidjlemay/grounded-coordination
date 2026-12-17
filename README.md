# Grounded Coordination in LLM Dialogue

Code and data for **"Grounded Coordination in LLM Dialogue: A Repeated-Measures Test for the
Shared Frame Subspace"** [ICLR 2027](https://openreview.net/forum?id=tIxc3VWdVK&referrer=%5BAuthor%20Console%5D%28%2Fgroup%3Fid%3DICLR.cc%2F2027%2FConference%2FAuthors%23your-submissions%29).

<!-- TODO at camera-ready: add OpenReview / arXiv links and the final BibTeX below. -->

The repository contains:

- the unsupervised **grounding estimator**: PCA-suppressed orthogonal Procrustes alignment, the
  participation ratio of the residual, and a magnitude-based frame dimension;
- the **permutation nulls**: row-shuffle, turn-matched and surface-matched;
- the **repeated-measures frame-coordination test** and its closed-form isotropic reference;
- the **turn-stratified content probe**;
- the **narrator control** and **cross-model pairing** controls for input shared between roles;
- the **synthetic validation** with a planted frame;
- the scripted **Director–Follower testbed** generator and the exact 2000-episode dataset used for
  every model in the paper.

## Layout

```
gen.py                         Procrustes and canonical correlations (imported by utils/)
utils/                         estimator, nulls, repeated-measures test, shared analysis code
exp_1_communicative_s5/        testbed generation, activation extraction, per-model analyses,
                               controls, sweeps, and SLURM scripts
exp_1_communicative_s5/data/
  mirror_task_dialogues_asymmetric_n2000.jsonl   the 2000-episode testbed used for every model
data/
  events_qwen2.5-32b-instruct_example.jsonl      one example events log (Qwen2.5-32B-Instruct)
paper/figures/                 figures as they appear in the paper
```

Run everything from the repository root. The code uses `from utils.X import Y` and
`python -m exp_1_communicative_s5.<script>`.

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Activation extraction needs a GPU and the model weights from the Hugging Face Hub. All
thirteen models in the paper are public. Every analysis after extraction runs on CPU.

## What is not included

The estimator operates on saved hidden-state arrays (`xA_*.npy`, `xB_*.npy`) per model, layer
and token position. Across thirteen models they come to tens of gigabytes, so they are not
included. `run_experiment.py` regenerates them from the released dataset.

## Reproducing the pipeline

```bash
# 1. (Optional) regenerate the testbed. The released file is the one used for every result;
#    the generator reproduces the generative process but is not guaranteed byte-identical.
python -c "
from exp_1_communicative_s5.mirror_task_generator_asymmetric import generate_dataset
generate_dataset('exp_1_communicative_s5/data/regenerated_n2000.jsonl', n_scenarios=2000, seed=0)
"

# 2. Extract activations and realized grounding-event labels for one model (GPU).
python -m exp_1_communicative_s5.run_experiment \
    --input_jsonl exp_1_communicative_s5/data/mirror_task_dialogues_asymmetric_n2000.jsonl \
    --model_id Qwen/Qwen2.5-32B-Instruct \
    --output_dir outputs/qwen2.5-32b-instruct/ \
    --n_scenarios 2000 --n_turns 4

# 3. Estimator + repeated-measures test, pooled and within-episode centered.
python -m exp_1_communicative_s5.evaluate --results_dir outputs/qwen2.5-32b-instruct/ --plot
python -m exp_1_communicative_s5.evaluate --results_dir outputs/qwen2.5-32b-instruct/ \
    --center_by_scenario --plot

# 4. Turn-matched and surface-matched nulls, and the branch contrast.
python -m exp_1_communicative_s5.run_null_controls \
    --results_dir outputs/qwen2.5-32b-instruct/ --out_dir analysis/null_controls/qwen2.5-32b/

# 5. Turn-stratified probe.
python -m exp_1_communicative_s5.probe_layer_position --results_dir outputs/qwen2.5-32b-instruct/
```

Every script takes `--help`. The SLURM scripts in `exp_1_communicative_s5/slurm_*.sh` are the
ones used on the Mila cluster. They read `$SCRATCH` and `$ARCHIVE` and take run lists from the
`*.txt` files next to them, so edit those paths for your cluster.

## Scripts by paper section

| Paper section / result | Script(s) |
|---|---|
| Grounding estimator | `utils/grounding_estimator.py`, `gen.py` |
| Permutation nulls: row-shuffle, turn-matched, surface-matched | `utils/null_controls.py`, `run_null_controls.py` |
| Repeated-measures frame coordination | `utils/pr_trajectory.py`, `evaluate.py` |
| Turn-stratified content decoding | `probe_layer_position.py` |
| Testbed and realized grounding events | `mirror_task_generator_asymmetric.py`, `run_experiment.py`, `llm_probe.py`, `utils/event_logger.py` |
| Within-episode centering | `utils/condition_centering.py`, `utils/grounding_estimator.py::center_by_scenario` |
| Sample size and identifiability (C1–C3) | `utils/subspace_id.py`, `build_table2.py` |
| Calibrating the null on synthetic data | `synthetic_generator.py`, `validate_synthetic.py`, `run_synthetic_sweep.py` |
| A shared space across models (Table 2) | `evaluate.py`, `build_table2.py` |
| Cross-model pairing | `run_cross_model.py` |
| Narrator control (frame or shared text?) | `run_narrator.py`, `analyze_narrator.py` |
| PCA-threshold and separation-margin sweeps | `run_sweeps.py` |
| Self/other split (Theorem 2(a) in practice) | `run_io_split.py`, `utils/subspace_id.py` |

Unless noted, scripts are in `exp_1_communicative_s5/`.

Some docstrings label analyses as work packages (`WP-A` … `WP-F`) and experiments (`E1` … `E10`)
from our revision plan. The plan is not part of the release. The labels match the table above:
WP-A = nulls (`run_null_controls.py`), WP-B = sweeps (`run_sweeps.py`), WP-C = self/other split
(`run_io_split.py`), WP-D = cross-model pairing (`run_cross_model.py`), WP-E = synthetic sweep
(`run_synthetic_sweep.py`), WP-F = narrator (`run_narrator.py`, `analyze_narrator.py`).

## Tests

```bash
python -m exp_1_communicative_s5.test_null_controls   # nulls on planted synthetic structure
python -m exp_1_communicative_s5.validate_synthetic   # planted-frame recovery, pooled vs centered
```

## Data format

`mirror_task_dialogues_asymmetric_n2000.jsonl`: one JSON object per scenario, with
`scenario_id`, `background`, `perspective_A` / `perspective_B` (each agent's private context),
and a scripted `turns` list (`turn_idx`, `speaker`, `listener`, `message`, ground-truth
`speaker_knows` / `listener_knows`, and the scripted `expected_event_type`).

`events_qwen2.5-32b-instruct_example.jsonl`: one JSON object per (scenario, turn), with the
scripted and realized `event_type`, each agent's per-turn ground truth (`gt_A_at_turn`,
`gt_B_at_turn`), each agent's behavioral prediction (`llm_A_predicts_B_knows`,
`llm_B_predicts_A_knows`), and the raw True/False logits used to derive it. Activation rows are
ordered like this file: scenario-major, turn-minor (row = 4·episode + turn).

## Citation

See `CITATION.cff`.

## License

MIT. See `LICENSE`.
