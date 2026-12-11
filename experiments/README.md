# Reproducing the released state-based experiments

## Scope and provenance

The release supports PBF (flow endpoints) and PBG (Gaussian endpoints) on eight
state-based OGBench environments. Each of the [16 presets](../configs/) specifies
the environment, endpoint distribution, and overrides to the [shared defaults](../utils/config.py).

The presets use the reference sampling settings in Table 2 of the camera-ready
supplement. The archived Table 1 evaluations used different candidate counts in
six cases. For those evaluations, pass `--config_override=eval_num_candidates=N`
to `python -m experiments.evaluate` with the archived count from this table.
The evaluation temperatures agree across both sets of settings.

| Method | Environment | Preset N | Archived Table 1 N |
| --- | --- | ---: | ---: |
| PBF | AntMaze-Medium | 2 | 8 |
| PBF | AntMaze-Large | 16 | 32 |
| PBF | Cube-Double | 2 | 8 |
| PBF | Puzzle-4×4 | 32 | 16 |
| PBF | Scene | 16 | 8 |
| PBG | Puzzle-4×4 | 16 | 32 |

The original result-producing Git SHA is unknown. The PBG Scene training
settings were reconstructed from its surviving run record.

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
