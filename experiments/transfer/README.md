# Report transfer study

[Read the protocol](protocol.md) and inspect the [question set with exact keys](problems.tsv). The pilot remains in [fusion](../fusion/). This study uses 150 new problems plus a separate repeat of 24 pilot problems for the original checkpoints. All model names, revisions and source weight hashes are in [pins.json](pins.json).

## Run from the repository root

```sh
python -m experiments.transfer.run --run
```

Use a prepared BF16 GPU with vLLM 0.22.0, a recent CUDA driver, roughly 230 GB free for the public model cache, merge and outputs, and sufficient host memory for the local weight combination. The command downloads revision-pinned public weights without sending any account tokens. It checks file hashes, runs each checkpoint in its own process, and records generations, completion counts and provenance in the ignored `runs/report-transfer-v1/` folder. The generated SmolLM3 merge is temporary. No GPU rental or data upload occurs in the command. Omit `--run` for a download-free dry run. Restarting uses only complete verified files under the identical plan.

To validate a local copy and export text-free counts, run

```sh
python -m experiments.transfer.run --verify
python -m experiments.transfer.score
```

Checking and scoring are CPU-only operations. Keep raw responses in private storage. Public results use counts per item and prompt. The original pilot and the transfer study use independent schedules.
