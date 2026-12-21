# OpenBench

Can black-box evaluations distinguish how language models combine specialist skills? We compare mixed reinforcement learning, multi-teacher on-policy distillation and weight merging on open checkpoints. Calibration on these models comes before any comparison of Claude Opus releases.

Read the [working paper](https://github.com/BrandeisPatrick/manuscripts/blob/main/openbench/paper.pdf). The [pilot](experiments/fusion/) and [transfer study](experiments/transfer/) have separate protocols. Raw responses stay in a private dataset. The public files contain counts and model provenance.

## Transfer to new problems and checkpoints

The [frozen test](https://github.com/BrandeisPatrick/openbench/blob/83a5d5f53ec0c6b7f9e49595370ea8549f7e1731/experiments/transfer/protocol.md) asks whether requiring a report lowers numerical accuracy more for multi-teacher on-policy distillation than for mixed RL. It uses 150 new science problems, two wordings, two scoring deadlines and six draws per prompt. The mean differences were −3.0 percentage points at 4B, +20.3 at 8B and +3.1 at 9B. Only 8B met the criteria. One of five controls also passed. At 9B, the starting checkpoint showed a larger gap (+5.7 points) than the distilled checkpoint. The measure failed the transfer test.

A separate [instruction-order check](https://github.com/BrandeisPatrick/openbench/blob/24e12dcf0ade724e3361729930f1a089a1527988/experiments/transfer/placement.md) was specified after inspecting the new 4B pair. It keeps the words fixed and moves the two sentences that specify the result line. For the 4B mixed-RL checkpoint, correct final labels rose from 22 to 833 out of 900 while correct labels anywhere rose from 819 to 833. At 8B, correct labels anywhere fell from 597 to 71 for mixed RL. At 9B, the two scores rose together for both checkpoints. This follow-up has separate draws and cannot change the original decision.

From the repository root, verify the public analyses offline with Python 3.12 or later.

```sh
python -m experiments.transfer.analyze
python -m experiments.transfer.placement
```

On a prepared GPU, one command runs the 17 configurations and the separate order check using the same weight cache. See the [instructions and output definitions](experiments/transfer/README.md) for resources and scoring.

```sh
python -m experiments.transfer --run
```

## First calibration study

The [4B pilot](experiments/fusion/results/4b/) contains 2,880 responses from four checkpoints on 24 science problems. When the model could show work, adding a three-line report reduced accuracy by 21.5 percentage points after multi-teacher distillation, 10.4 after mixed RL and 2.1 after task arithmetic. A one-line compliance gap fell from 84.7 to 1.4 points after a wording change. These are exploratory results. No proprietary model was evaluated.

### Reproduce the pilot analysis

From the repository root, with Python 3.12 or later, run

```sh
python -m experiments.fusion.profiles --check
python -m experiments.fusion.reproduce
```

The first command checks contrasts against [published scores](experiments/fusion/published/scores.csv). The second checks the pilot and follow-ups from public question-level counts. Both run offline. The [study notes](experiments/fusion/README.md) give the sources, the benchmark ordering and the interpretation of each column.

### Run the paired science pilot

```sh
python -m experiments.fusion.pilot                    # show the plan
python -m experiments.fusion.pilot --size 4b --run    # one prepared GPU
python -m experiments.fusion.pilot --size 4b --score-only
```

The primary run uses three presentation rules. Two separate [follow-ups](experiments/fusion/followup.md) test requests for one-line answers. Only `--run` loads weights. The pilot estimates measurement noise and checks the design. The released problems are unsuitable as a confidential evaluation set.

## Development and data

```sh
uv sync
uv run python -m pytest -q
uv run ruff check .
uv run openbench data status
```

Use the data commands in [the study notes](experiments/fusion/README.md) to archive a completed run and verify its manifest. The storage CLI in `src/openbench` handles checksums and private dataset transfers.

[MIT license](LICENSE) covers the project code. Model weights and benchmark resources retain their own terms.
