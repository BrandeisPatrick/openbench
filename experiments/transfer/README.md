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

## Instruction-order follow-up

The separate [placement protocol](placement.md) was selected after inspecting the new 4B pair. For the six matched checkpoints, it compares fresh samples from wording B to a permutation that moves two instructions to the end. Run it on the same GPU after the main acquisition. It uses a separate schedule and folder.

```sh
python -m experiments.transfer.order --run
python -m experiments.transfer.order --verify
```

## Analyze and verify

To regenerate the tables from both private run folders, run the following commands at the OpenBench root.

```sh
python -m experiments.transfer.score
python -m experiments.transfer.analyze --write
python -m experiments.transfer.placement --extract --write
```

The verification commands below need only the public counts, the original question sets and the Python standard library. They check the registered decision and then the exploratory audit. These commands do not run inference or write into the result folders.

```sh
python -m experiments.transfer.analyze
python -m experiments.transfer.placement
```
