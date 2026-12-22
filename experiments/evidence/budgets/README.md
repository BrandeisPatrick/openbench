# Do models respond to the number of tokens requested?

[Protocol before collection](https://github.com/BrandeisPatrick/openbench/blob/2b9eb1a4a928bf8e29a4587ba522517233f95686/experiments/evidence/budgets/protocol.md) · [Pinned weights](pins.json) · [Response windows and prompts](design.py) · [Comparisons](results/contrasts.csv)

We change just the final instruction on 48 familiar problems. One version asks the model to think for 512 or 1,536 tokens. A second version phrases the same request differently. A third asks for a maximum. A control supplies the same number as an exercise ID. All have the same hard limit of 2,560 generated tokens. The experiment measures whether the requested number affects the length of the response. It does not measure hidden reasoning, the effect of difficulty or a model's training algorithm.

## Design

The primary comparison is L1-Exact minus DeepScaleR at 1.5B. We repeat the comparison at 7B against the parent identified by the L1 model tree. The 1.5B math RL control compares DeepScaleR with R1-Distill. Both Exact models come from the same project. The 1.5B L1-Max model received additional training after Exact. See the [lineage notes](protocol.md#known-intervention) for the source and limitations of each comparison.

Give a normal stop +1 if it lands within 25% of the requested budget, −1 if it lands within 25% of the opposite budget and zero otherwise. Count capped replies as zero. Subtract the corresponding mean for item identifiers and multiply by 100. A model that always returns the same length averages zero. A change of ten points is our chosen practical margin.

## Results

On the original request, L1-Exact exceeded its parent by 72.9 points at 1.5B and 75.0 at 7B. With the paraphrase the gaps were −3.1 and +43.2. The ordinary math RL comparison passed on neither wording. The primary test passed, but the joint transfer condition failed.

At 1.5B, 56 of 96 L1-Exact samples stopped within range of the 512-token target on the original request. On the paraphrase none did. At 7B, 58 and 44 did, respectively. Each target is a request within the prompt. The service did not impose that target.

We then calculated the loss of advantage from rewording. The [paired changes](results/wording.csv) were 76.0 points at 1.5B (95% interval 59.9 to 92.2) and 31.8 at 7B (18.2 to 45.3). This post hoc contrast pairs templates, retains each draw and subtracts the paraphrase gap from the original gap. Identifier responses cancel. No new queries were made. Two releases from a single project cannot identify a unique recipe.

## Reproduction

Verify the public results offline from the project root. This reads numerical counts and the acquisition metadata.

```sh
uv run python -m experiments.evidence.budgets.analyze
uv run python -m experiments.evidence.budgets.wording
```

Use the shared [GPU setup](../README.md#run) to acquire a new panel. The first command is a dry run. The second downloads public weights, verifies the inputs and runs inference. The last checks the records under the ignored `runs/evidence-budgets-v1/` directory. No credentials or remote uploads are needed.

```sh
python -m experiments.evidence.budgets.run
python -m experiments.evidence.budgets.run --run
python -m experiments.evidence.budgets.run --verify
```

To regenerate numerical tables from a local run, work in a separate checkout.

```sh
uv run python -m experiments.evidence.budgets.analyze --export
uv run python -m experiments.evidence.budgets.analyze --write
uv run python -m experiments.evidence.budgets.wording --write
```

## Data dictionary

- `provenance.json` records model revisions, runtime versions and checksums. `counts.csv.gz` is one row per generated response with trial IDs, input and output lengths, normal stop and strict boxed-answer correctness. Text stays private.
- `levels.csv` has 96 observations per model, wording and target. Token lengths include all generated tokens. Hit, opposite, capped and boxed-correct percentages use all observations. Tracking is hit minus opposite.
- `scores.csv` subtracts each model's identifier score from its instruction score. `contrasts.csv` subtracts the second model from the first. Intervals resample whole templates 10,000 times within topic. Block columns split the two draws. Omission ranges drop one topic at a time. The 15% and 35% windows are sensitivity checks. The net token count subtracts short from long target, identifier from request, then the second model from the first for paired contrasts.
- `clipping.csv` simulates stopping identifier trials at the displayed number. Naive treats a clipped reply as finished. Visible gives that reply zero. Bounds permit all feasible subsequent stops. All four changes are relative to the original identifier score.
- `decision.json` applies the frozen test to the primary comparison and to the joint pattern across both sizes, both exact phrasings and the math RL control. All other comparisons are descriptive.
