# Report transfer study

[Read the protocol](protocol.md) and inspect the [question set with exact keys](problems.tsv). The pilot remains in [fusion](../fusion/). This study uses 150 new problems plus a separate repeat of 24 pilot problems for the original checkpoints. All model names, revisions and source weight hashes are in [pins.json](pins.json).

## Run from the repository root

To reproduce the full transfer study and the later order experiment, use `python -m experiments.transfer --run` on a prepared GPU. With no flag this prints both plans. `--verify` checks the downloaded records without loading weights. Each part keeps its own immutable inputs, model order, and response folder.

For the original transfer protocol alone, run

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

## Results

The three estimated differences in loss for MOPD minus mixed RL at 1,024 tokens were −3.0, +20.3 and +3.1 percentage points at 4B, 8B and 9B. The [screen](results/screen.csv) required all three. Only 8B passed. The 9B parent also passed (+5.7), triggering the control veto. A direct post hoc comparison put the parent’s loss 2.7 points above that of its distilled descendant (95% paired interval 1.1 to 4.2). Lowering the cutoff could not separate those two checkpoints in the predicted direction.

In the [order experiment](results/order_effects.csv), each row below compares six draws per question in each order, 900 per condition. Entries are changes in percentage points when the instruction specifying the final line comes last.

| Checkpoint | Exact final label | Correct label anywhere |
|---|---:|---:|
| Qwen3 4B mixed RL | +90.1 | +1.6 |
| Qwen3 4B MOPD | +86.6 | −5.1 |
| Qwen3 8B mixed RL | +2.2 | −58.4 |
| Qwen3 8B MOPD | +1.8 | −33.2 |
| Qwen3.5 9B mixed RL | +9.3 | +9.3 |
| Qwen3.5 9B MOPD | +16.6 | +16.6 |

The 4B mixed-RL model already produced a correct labeled answer in 819 of 900 fresh responses in the original order. Only 22 were on the last line. In the new order both counts were 833. These two scores do not check the full report. For all conditions and both limits see the [raw counts by prompt form](results/location_totals.csv).

## Reading the public results

A row in `counts.csv` is a set of six draws on one problem, model and prompt, scored at one token limit. Both limits refer to the same responses. Never sum the two limits to count responses. The `pilot` topic denotes the separate 1,152 repeated pilot attempts. It is excluded from the transfer decision. The other topics cover 61,200 fresh attempts. Short names in [pins.json](pins.json) identify the four series, the source repositories and the exact versions. The only constructed checkpoint, `sm_merge`, uses the same coefficient for all three specialist deltas as specified in the protocol. Its local weight hashes are in the run provenance.

| File in [results](results/) | Interpretation |
|---|---|
| `provenance.json` | Plan digest, runtime, model revisions and output file hashes for the transfer study |
| `counts.csv` | Counts by problem, checkpoint, form and scoring limit. `first3` counts correct draws among indices 0–2. `tokens` sums completion lengths truncated at this limit. |
| `levels.csv` | Counts pooled across the two wordings per condition. Loss and its interval are in percentage points. |
| `contrasts.csv` | Paired differences, intervals, sensitivity to parsing, unresolved cases and omission of one topic at a time |
| `screen.csv` | The three test comparisons and five control comparisons. For a control, meeting the rule is a false alarm. |
| `planning.csv` | Post hoc precision scenarios for a single paired mean at 80% power under the observed problem variance. The five-point transfer threshold is separate. |
| `order_provenance.json` | Separate plan, runtime and checksums for 10,800 extra responses |
| `locations.csv` | Per-problem counts for the two response collections. The transfer rows rescore the existing responses. Only rows marked `order` are new. |
| `location_totals.csv` | Counts out of 900 per model, wording and deadline on the new problems |
| `parser_contrasts.csv` | Change in the loss difference across answer definitions and wordings |
| `order_effects.csv` | Moved minus original, in percentage points. The location gap subtracts the change in correct labels anywhere from the change in correct final labels. |

`correct` uses the numeric last-line rule. `strict` requires a correct exact result line at the end. `anywhere` requires one distinct correct value across all exact result lines. `single` also rules out repeated labels. `displaced` counts correct unambiguous labels without a correct label on the final line. `conflict` counts responses with two or more distinct labeled values. `joint` requires both numerical accuracy and the full requested format. All response rates retain capped and unparseable outputs. Timeout, unparseable and wrong-number columns are mutually exclusive failures.

In `contrasts.csv`, the six rows with `posthoc=True` compare the parent directly with the distilled checkpoint at both deadlines for all three pairs. We added these after inspecting the 9B control. They preserve the pairing over problems and do not enter the decision.

The post hoc cross-tabulation in `label_only` counts responses with an unambiguous correct labeled value anywhere that fail the numerical last-line rule. Some responses counted in `displaced` still end in the correct number without an exact label. The two counts can therefore differ. Neither changes the original screen.

For the main data, `plain` and `report` denote pair A and the suffix `_b` denotes pair B. For the order study, `original` is a fresh repeat of Report B and `moved` specifies the RESULT rule at the end. The new draws use different seeds from the original study. Across every table, uncertainty intervals come from whole-problem resampling. The analysis does not estimate between-training-run variance.
