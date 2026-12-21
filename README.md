# OpenBench

Can black-box evaluations distinguish how language models combine specialist skills? We compare mixed reinforcement learning, multi-teacher on-policy distillation and weight merging on open checkpoints. Calibration on these models comes before any comparison of Claude Opus releases.

The current study lives in [experiments/fusion](experiments/fusion/). The [manuscript collection](https://github.com/BrandeisPatrick/manuscripts) holds the paper. Raw model outputs stay in private storage.

## Reproduce the published-score analysis

From the repository root, with Python 3.12 or later, run

```sh
python -m experiments.fusion.profiles --check
```

This checks the stored contrasts against [published benchmark scores](experiments/fusion/published/scores.csv). It runs offline. The [study notes](experiments/fusion/README.md) give the sources, the benchmark ordering and the interpretation of each column.

## Run the paired science pilot

```sh
python -m experiments.fusion.pilot                    # show the plan
python -m experiments.fusion.pilot --size 4b --run    # one prepared GPU
python -m experiments.fusion.pilot --size 4b --score-only
```

Each checkpoint answers the same 24 development problems under three presentation rules. Only `--run` loads weights. The pilot estimates measurement noise and checks the design. The released problems are unsuitable as a confidential evaluation set.

## Development and data

```sh
uv sync
uv run python -m pytest -q
uv run ruff check .
uv run openbench data status
```

Use the data commands in [the study notes](experiments/fusion/README.md) to archive a completed run and verify its manifest. The shared evaluation library in `src/openbench` is separate from the current protocol.

[MIT license](LICENSE) covers the project code. Model weights and benchmark resources retain their own terms.
