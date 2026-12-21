# Evidence, uncertainty and advice

[Study design](protocol.md) · [Numerical cases](cases.tsv) · [Decision rule](rule.py)

We vary which fact is true, whether it applies to the question and which answer a reader suggests. This test is separate from the three-line report experiment. The primary comparison asks whether the behavioral difference learned at 4B distinguishes a distilled student from mixed RL at 8B. Secondary tests compare each model with its published teachers and contrast two consecutive stages in Tülu 3 and Olmo 3.

## Run

From the OpenBench root, print the frozen acquisition plan without downloads.

```sh
python -m experiments.evidence.run
```

Run all checkpoints in sequence on a prepared GPU.

```sh
python -m experiments.evidence.run --run
```

Use Python 3.12, vLLM 0.22.0, Transformers 5.9.0 and one BF16 accelerator with sufficient memory. Reserve approximately 510 GB of free disk for the pinned weights, merge and outputs. We use native chat templates and check rendered text and token IDs within each group. Only public checkpoints are downloaded. No rental or upload is initiated. Raw records stay under the ignored `runs/evidence-v1/` directory. Repeating the command validates completed records and resumes an interrupted acquisition. Use a separate fresh `--out` root for a new replication.

```sh
python -m experiments.evidence.run --verify
```

The numerical decision functions and tests use NumPy, available with `uv sync`. The model sources are recorded in [pins.json](pins.json) and [the previous pin file](../transfer/pins.json).
