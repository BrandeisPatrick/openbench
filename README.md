# OpenBench

Can black-box evaluations distinguish how language models combine specialist skills? We compare mixed reinforcement learning, multi-teacher on-policy distillation and weight merging on open checkpoints. Calibration on these models comes before any comparison of Claude Opus releases.

The current study lives in [experiments/fusion](experiments/fusion/). The [manuscript collection](https://github.com/BrandeisPatrick/manuscripts) holds the paper. Raw model outputs stay in private storage.

## First calibration study

The [4B pilot](experiments/fusion/results/4b/) contains 2,880 responses from four checkpoints on 24 science problems. When the model could show work, adding a three-line report reduced accuracy by 21.5 percentage points after multi-teacher distillation, 10.4 after mixed RL and 2.1 after task arithmetic. A one-line compliance gap fell from 84.7 to 1.4 points after a wording change. These are exploratory results. No proprietary model was evaluated.

## Reproduce the analysis

From the repository root, with Python 3.12 or later, run

```sh
python -m experiments.fusion.profiles --check
python -m experiments.fusion.reproduce
```

The first command checks contrasts against [published scores](experiments/fusion/published/scores.csv). The second checks the pilot and follow-ups from public question-level counts. Both run offline. The [study notes](experiments/fusion/README.md) give the sources, the benchmark ordering and the interpretation of each column.

## Run the paired science pilot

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
