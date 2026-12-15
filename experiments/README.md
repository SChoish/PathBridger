# Reproducing the released state-based experiments

## arXiv v2 presets

The 16 [PBF and PBG presets](../configs/) use the environment-specific settings
in [arXiv v2, Appendix B.2, Tables 5–6](https://arxiv.org/html/2608.29061v2#A2), layered over the
[shared configuration](../utils/config.py). In particular, PBF Cube-Double uses
`eval_num_candidates: 1` and `eval_temperature: 0.0` (Table 5).
PBG Puzzle-3×3 and Puzzle-4×4 inherit the shared endpoint goal-sampling
probabilities `(0, 0, 1, 0)` from Table 4.

These are settings from the manuscript, not a new execution or verification of
Table 1. To match its aggregation protocol, evaluate four training seeds at
800k, 900k, and 1M updates, using 50 episodes per goal at each checkpoint.
Average checkpoints within each seed before computing the mean and standard
deviation over seeds. The single-checkpoint commands below are examples.

## Historical settings and provenance

The [initial release](https://github.com/SChoish/PathBridger/tree/8f3df3bb36f17a9d178208c5bae5bbe315707ff1)
preserves the previous presets and [archived Table 1 evaluation overrides](https://github.com/SChoish/PathBridger/blob/8f3df3bb36f17a9d178208c5bae5bbe315707ff1/experiments/README.md).
In that release the default PBF Cube-Double preset used `(N,T)=(2,0.25)`,
the archived evaluation notes documented `(8,0.25)`, and the two PBG Puzzle
presets used endpoint goal-sampling probabilities `(0, 0.5, 0, 0.5)`.
Use the pinned release for those training presets; do not mix its settings
with the v2 evaluation settings when reporting results.

The original result-producing Git SHA is unknown. The PBG Scene training
settings were reconstructed from its surviving run record. This update does
not change the training-objective protocol. The `historical-v1` evaluation
flag controls environment resets, not checkpoint provenance, training
objectives, or endpoint sampling.

## Installation

Install the appropriate JAX build for your accelerator, then run `pip install -e .`.
Run the following commands from the repository root.
Weights & Biases is optional (`pip install -e ".[tracking]"`); CSV/JSON output
works without a W&B account.

The CPU run used Python 3.12, JAX 0.12.0.1, Flax 0.12.10 and OGBench 1.2.1.

## Generate and run commands

The script prints commands by default. It resolves the configuration, run,
checkpoint, and result paths so the printed commands can also be run directly.

```bash
# One method/environment, training followed by evaluation. Prints commands only.
python experiments/reproduce.py \
  --algorithm pbf --env cube_double --seeds 0 --phase all \
  --dataset-dir /path/to/ogbench --run-root exp/reproduction \
  --eval-protocol historical-v1

# Run the same selected experiment.
python experiments/reproduce.py \
  --algorithm pbf --env cube_double --seeds 0 --phase all \
  --dataset-dir /path/to/ogbench --run-root exp/reproduction \
  --eval-protocol historical-v1 --execute

# Print the complete PBF/PBG × eight-environment plan for four chosen seeds.
python experiments/reproduce.py --algorithm all --env all --seeds 0,1,2,3
```

The seeds in the last example are a user-selected run plan, not an assertion
that the original paper used those exact seed identifiers. All methods and
environments for the first requested seed precede the next seed. Execution is
sequential; the script does not allocate GPUs or create parallel workers.
It uses the current Python interpreter. `--dataset-dir` can be omitted to use OGBench's normal resolution.

Defaults are 1,000,000 updates, checkpoints every 100,000 updates, and a final
checkpoint. In-process evaluation is disabled in generated training commands;
the standalone evaluator runs afterward. Existing run metadata and evaluation
results are rejected on execution to prevent accidental replacement. For
training resume, use the existing `main.py --restore_path=...` interface.

Evaluate an existing generated run:

```bash
python experiments/reproduce.py \
  --algorithm pbf --env cube_double --seeds 0 --phase eval \
  --run-root exp/reproduction --checkpoint-step 1000000 \
  --eval-protocol deterministic-v1 --execute
```

For shorter integration runs, set `--train-steps` explicitly. A short run is a
smoke test and must not be compared as a 1M-update paper result.

## Checkpoint evaluation

To evaluate a checkpoint from an individual training run:

```bash
python -m experiments.evaluate --agent=configs/pbf_cube_double.yaml \
  --checkpoint_dir=exp/cube_double/checkpoints --checkpoint_step=1000000 \
  --eval_protocol=historical-v1 --episodes=50
```

Pass the same `--dataset_dir` used for training if you supplied local data.
Earlier PBF/PBG checkpoints with a deterministic bridge and an IDM can be
loaded with the corresponding current preset. Evaluation schema v3 omits
the retired prefix settings. Resolved configuration hashes include the fields
in the current schema, so hashes can differ across releases.

## Evaluation and reporting

The script explicitly selects tasks 1–5 and 50 episodes per task (250 total)
unless `--episodes` is changed. Success means any `info['success']` within the
episode. Overall success is the unweighted mean of task success rates.
Different evaluation contracts must remain separately labeled:

| Protocol | Contract and use |
| --- | --- |
| `historical-v1` | Compatibility default. Environment resets receive task options without explicit episode/reset/action-space seeds. |
| `deterministic-v1` | Explicit task/episode reset and action-space seeding, including temporary NumPy reset seeding. Use for paired comparisons. |

The script preserves `historical-v1` as its default and always emits the
chosen protocol in the command. Do not pool results from both protocols as
if their reset panels were identical. Training-objective protocol and
evaluation protocol are separate concepts; selecting deterministic evaluation
does not switch the training objective to `manuscript-v1`.

Each run is stored under `RUN_ROOT/seed_S/ALGORITHM_ENV/`. A generated evaluation
writes `evaluation/PROTOCOL/step_STEP.json` and a separate `_episodes.json`
trace. The evaluator records checkpoint file hashes, dataset identity,
configuration hashes, checkpoint step, task counts, sampling settings, and the
effective evaluation protocol. Keep those records with any published table.

For multiple training seeds, first compute each seed's task and overall
success rates; then report the mean and standard deviation across training
seeds. Episodes within one trained policy are not independent training runs.
Always state the checkpoint selection rule (for example, final 1M checkpoint)
and distinguish final scores from best-checkpoint scores.
