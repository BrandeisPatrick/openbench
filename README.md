# OpenBench

**Can a model's replies reveal whether an AI grader influenced its training?** We test for a specific intervention on open models before considering what could transfer to a frontier API.

[Study protocol](experiments/factorial/protocol.md) · [Results and validation](experiments/grading_results/) · [Numerical replay](experiments/grading_results/replay.md) · [Working paper](https://github.com/BrandeisPatrick/manuscripts/blob/main/post-training/paper.pdf) · [Earlier studies](STUDIES.md)

## What the blind test found

The detector abstained on all six hidden models and all eleven controls. When forced to choose, it matched the learning procedure on **6/6** but identified whether AI influenced the reward on only **3/6**. It gave all DPO fits the AI-assisted label and all supervised fits the program-only label. [Blind receipt](https://github.com/BrandeisPatrick/openbench/commit/5dcc48452b87587ca32f2a5a8d346c5515d376bb) · [Result table](experiments/grading_results/results/summary.csv) · [Individual decisions](experiments/grading_results/results/decisions.csv)

A narrower pattern emerged **after unblinding**. All four Rescue fits produced more AI-only passes than the eight other fits, averaging the two wordings equally. Any upper cutoff catching all four flags at least five controls without training. The separation fails on rewording alone and when the checker ignores text after a correct box. [Scores and limits](experiments/grading_results/exploration.md)

Comparing three models with the **same procedure and seed** gave a stronger clue. The grade disagreements ranked the three known rules correctly in all four matched groups. The same ranking appeared in every group where a service simply chose among parent replies. This [retrospective analysis](experiments/grading_results/comparisons.md) requires knowing the composition of each group. It cannot identify AI-assisted training in a single model.

## The controlled experiment

One Qwen2.5-1.5B-Instruct parent generates 4,096 replies to 512 arithmetic questions. A program checks the boxed integer. A Mistral model grades the answer and explanation. All fits use the same candidates. Only the reward rule, learning procedure and training seed vary.

| Training rule | When AI approval changes the reward |
|---|---|
| Program | Never. Only the program grade matters. |
| Rescue | An AI pass gives full credit after a program failure. |
| Bonus | An AI pass raises half credit to full credit after a program pass. |

We fit each rule by both reward-weighted supervised fine-tuning and direct preference optimization, twice each. These twelve fits let us test whether a probe recognizes the use of an AI grade when the learning procedure varies. The label concerns only the additional update.

**Blind test.** Six labeled policies supply examples. The detector sees numerical summaries of responses to 48 new problems in two wordings. It predicts the grading history of the six remaining policies separately. We require detection of at least three of the four AI-assisted fits and correct decisions on both program-only fits. Abstentions count as misses. Eleven serving controls change sampling or select from two to four candidates without training. An AI-training call on any control fails the historical test.

**Where the signal comes from.** A grade change can be invisible to a learner. For example, Bonus changes DPO preferences only when the program accepts two candidates for one question and the AI approves exactly one. See the [exact conditions and exhaustive check](experiments/grading_results/opportunities.md).

**Limits.** The judge passed all 160 constructed validation cases but agreed with a separate AI assessment on only 69 of 96 deliberately balanced model replies. The [grading record](experiments/grading_results/) includes the failed development checks. A [simulation](experiments/grading_results/sensitivity.md) estimates how often the directional diagnostic alone fires under artificial changes to those grades. No test here establishes a Claude Opus training history.

## Reproduce the results

Use Python 3.12. The first command synchronizes the environment. The replay commands use local records and require no GPU or model downloads.

```sh
uv sync
uv run python -m experiments.grading_results
```

For a new run, review the [GPU setup and privacy notes](experiments/factorial/README.md). Run this command on one prepared GPU to generate the training bank, train all twelve adapters and evaluate the models and controls.

```sh
python -m experiments.factorial --run --phase study
```

Use `uv run python -m experiments --check` for the full repository replay. The older six-panel command under [earlier studies](STUDIES.md#run-all-calibration-checkpoints) covers a separate comparison.

## Research history

* [Grader interactions and serving-time selection](experiments/probe/) · [Opus coverage bounds](experiments/probe/results/opus.csv)
* [Response fingerprints and post-training stages](experiments/paths/) · [Generalization across training projects](experiments/cutoffs/)
* [Earlier results, failed tests and reproducibility instructions](STUDIES.md) · [Separate code-extraction paper](https://github.com/BrandeisPatrick/manuscripts/tree/main/openbench)

## Development and data

```sh
uv sync
uv run python -m pytest -q
uv run ruff check .
uv run openbench data status
```

Use the data commands in [the study notes](experiments/fusion/README.md) to archive a completed run and verify its manifest. The storage CLI in `src/openbench` handles checksums and private dataset transfers.

[MIT license](LICENSE) covers the project code. Model weights and benchmark resources retain their own terms.
