# Can model responses reveal a change in post-training?

[Working papers](https://github.com/BrandeisPatrick/manuscripts) · [Design before scoring](https://github.com/BrandeisPatrick/openbench/blob/26a67e714ff430ea4f66ce5588828cfadbf9e53a/experiments/identify/protocol.md) · [Numerical results](results/) · [Reproduction](#reproduction)

A model can gain accuracy because the training recipe changed, because the underlying model changed or because inference used more tokens. A useful predictor should identify the change under realistic alternatives. We evaluated that idea on checkpoints whose training histories are documented.

**A common reference can correct the decision threshold.** We learned a direction of change in benchmark performance and response length at one model size and tested it on pairs at the two other sizes. We asked whether the weighting rule changed from unit to adaptive, changed from adaptive to unit or stayed the same. No teacher responses enter that predictor.

| At a 16,384-token cap | No switch correct / 18 | Switch direction correct / 18 | Total / 36 |
|---|---:|---:|---:|
| Compare endpoints | 0 | 9 | 9 |
| Remove the overall mean within each channel | 6 | 9 | 15 |
| Measure the response to doubling the cap | 5 | 10 | 15 |
| Subtract the difference between initial checkpoints | 12 | 14 | 26 |
| Subtract the difference between two companion students | 18 | 18 | 36 |
| Use companions that switch from unit to adaptive weights | 1 | 9 | 10 |

The companion students used the same recipe at both sizes, with early imitation of teacher answers. The last row deliberately violates that assumption with different students. All 36 comparisons reuse 18 training runs in the same Qwen3.5 study. They compare separately trained models. Model size, starting checkpoint and teacher pool change together. Their separate effects remain unknown.

## What transferred?

* **Calibration.** When the starting model is accessible, the six changes in accuracy recovered a single teacher's specialty on [8/9 checkpoints](results/accuracy.csv), compared with 3/9 from endpoint scores alone. Choosing the domain with the largest gain got [7/9](results/specialty_baseline.csv).
* **Specificity.** The binary weighting classifier got 16/18 correct, then labeled [all six fixed approximations](results/controls.csv) adaptive. Adding those approximations to a new classification problem did not reliably separate them from adaptive weighting. The more defensible interpretation is a shift in the relative emphasis of the training signal.
* **Inference.** A binary detector intended to recognize weighting changes also flagged [all 18 increases in the output limit](results/transitions.csv) under unchanged weights. Joint prediction of the training and cap directions gave [33/54](results/limits_summary.csv) using scores, 42 with lengths and 45 with both. With the combined rule, 24/62 additional checkpoints still received a false weighting change when only the cap changed.
* **Reference sensitivity.** [Seven of 18 individual references](results/companions.csv) gave 36/36. Without the two AIME suites, the original companion gave 19/36. In the [separate accuracy-only experiment](results/math_summary.csv), the math student reference gave 12/12 from AIME to AIME and 7/12 from AIME to MATH-500. That experiment used only seed 42.
* **Tuning decisions.** Choosing per-domain recipes at 2B came within [0.028 percentage points](results/tuning.csv) of the best retrospective choice on the six larger-model tests. A simple choice of the corresponding specialist was close, and the estimated advantage over that choice changed sign when the suites were swapped. Knowing the method label did not guarantee good forecasts of score changes.
* **Different projects.** The earlier text openings gave [3/6 correct](results/opening_summary.csv) on the direct mixed-RL versus distillation question after adjusting for the parent. On earlier science problems, stopping at the 2,048-token cap also gave [3/6](results/science_summary.csv). A forced choice between one student and one merge can look much easier than classifying either alone.

These are exploratory offline analyses on previously seen measurements. Holding out all examples at a size or in a project prevents that group's labels entering the fit. It does not make the study prospectively blind. We have no validated rule for identifying a change in Claude's training. The checks do not isolate pretraining.

## What the adjustment does

Each size pair has one common offset for its twelve comparisons. The [allowable ranges](results/offsets.csv) use true labels after scoring. They are diagnostics, never fitting inputs. Within a size pair, all raw switch directions already rank in the correct order at 16K. Subtracting the companion changes where those groups fall relative to the decision thresholds.

A correction to the [first diagnostic table](https://github.com/BrandeisPatrick/openbench/blob/398863e33e684dbbfb6b4e88083311072185626e/experiments/identify/results/offsets.csv) tightens three of six ranges. The first calculation used the wrong side of the no-switch band for switches. The code now tests both sides of every endpoint against the predictions. This correction changes no classification or resampling result.

Post hoc [calibration checks](calibration.py) use the same measurements. They were added after seeing the primary results. At 16K, centering on eight other comparisons with the other two student seeds in a balanced panel also gives 36/36. This requires the other pairs and their balanced composition. With a single reference from the next training seed, stable unit and stable adaptive runs give 34 and 33 correct, compared with 10 and 11 when the reference itself switches. Both rotations are in [centering.csv](results/centering.csv).

A stronger single-pair baseline uses just the proportion of AIME samples that hit the cap. It requires a labeled training size and no reference at the target sizes. This post hoc check gave [32/36 at 16K and 27/36 at 8K](results/math_features.csv). It uses 60 math questions and 64 responses per question. We did not establish that a companion is necessary.

## Reproduction

Use Python 3.12 with the development dependencies from this repository. From its root run

```sh
uv sync
uv run python -m experiments.identify
uv run python -m pytest -q tests/test_identify.py
```

The analysis reads only public numerical inputs, checks their hashes and compares freshly generated results with 36 committed tables. It never downloads model weights or queries a model. To save a separate copy use `uv run python -m experiments.identify --export /path/to/empty-folder`. The wider project verifier is `uv run python -m experiments --check`.

For maintainers who hold the two private arrays of saved responses, a separate export command can regenerate the numeric inputs. It requires the unmodified [DN-MOPD checkout](https://github.com/LiXin97/DN-MOPD/tree/7a973203a765f6d54ec6e5457debd5015f90b667) at that revision, including the reproduction folder. The original OpenBench folders are named `evidence-routing-v1` and `dn-rewrite-v1`.

```sh
uv run python -m experiments.identify.records --grades /path/to/DN-MOPD --runs /path/to/runs --out /path/to/empty-folder
```

This last command checks input hashes, matched cases and scores, then writes observations without question or response text. Independent readers can reproduce the statistics from the public files. Without the private replies they cannot inspect the original wording or repeat the conversion of earlier replies to numeric similarities.

## Source and data dictionary

[Li et al., Beyond Teacher Assignment](https://arxiv.org/abs/2609.35347v1) provide the training interventions and [public evaluation records](https://github.com/LiXin97/DN-MOPD/tree/7a973203a765f6d54ec6e5457debd5015f90b667/reproduce). We adapted their numeric grades, output token counts and cap hits under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They already described the gains from changing domain weights and the performance of fixed alternatives. Our prediction, cross-size reference, calibration and tuning analyses are new computations on their measurements. No third-party benchmark questions appear in these files.

* [inputs.json](results/inputs.json) lists the pinned sources and hashes. [counts.csv.gz](results/counts.csv.gz) records the number correct and number reaching the cap for each question, cap and configuration. [output_tokens.csv.gz](results/output_tokens.csv.gz) stores sums of output tokens. Multiplying the rounded per-question means by the sample count and rounding to the nearest integer recovers all 960 published cell means to within 0.00000001 tokens. The six suites cover 1,243 questions, 80 configurations and 3,095,680 graded draws across two caps. [math_counts.csv](results/math_counts.csv) contains 192,000 additional grades for 12 of those configurations. See the [model keys](https://github.com/LiXin97/DN-MOPD/tree/7a973203a765f6d54ec6e5457debd5015f90b667/reproduce#model-keys).
* [openings.csv](results/openings.csv) covers 36,864 earlier OpenBench replies, from [routing](../evidence/routing/) and [replication](../replication/). Each row reports repeated-draw similarity and cross-instruction similarity before and after an update, then cross-model similarity. See [design.py](design.py) for group aliases. The [science check](science.md) reads the earlier [counts](../transfer/results/counts.csv) for 14 configurations, 50,400 replies, each measured at two deadlines.
* In the [fixed-cap outputs](results/companion_predictions.csv) +1 means a switch toward the second rule, −1 toward the first, 0 no switch, and −2 an unresolved tie. In the [joint analysis](results/limits.csv), `fixed` retains a constant rule, so a claim of adaptive computation is incorrect even though the numerical weights changed. In the [stress test](results/companions.csv), `imitator` instead deliberately scores a fixed approximation as a shift in emphasis. `specific` asks for an exact distinction between it and adaptive weighting. The tests answer different questions.
* In sensitivity tables `low` and `high` are empirical 2.5th and 97.5th percentiles. Question resampling retains repeats, caps and models together within suites. Sampling-budget tables use repeated subsets of archived observations. Neither gives an interval over new model families.

## Analysis sequence

These links preserve when the questions were written. Every extension follows inspection of the preceding results. The study was never a single preregistered confirmatory experiment.

| Recorded design | Representative outputs |
|---|---|
| [Recovery and decisions](https://github.com/BrandeisPatrick/openbench/blob/26a67e714ff430ea4f66ce5588828cfadbf9e53a/experiments/identify/protocol.md) | [Single candidates](results/predictions.csv), [per-model forecasts](results/forecast.csv), [tuning choices](results/selection.csv) |
| [Closer alternatives and follow-ups](followup.md) | [Alternative labels](results/alternatives.csv), [tuning uncertainty](results/utility.csv), [factorial effects](results/factors.csv), [permutation counts](results/permutations.csv) |
| [Output limits](https://github.com/BrandeisPatrick/openbench/blob/2d99edc9452e64fa1e93a72ac47147ed953d1868/experiments/identify/limits.md) | [Joint predictions](results/limits.csv) |
| [Changing the starting model](https://github.com/BrandeisPatrick/openbench/blob/d1a31a9281d2384c334ac763b22257787da21981/experiments/identify/lineage.md) | [Recipient comparisons](results/lineage_summary.csv) |
| [Available references](https://github.com/BrandeisPatrick/openbench/blob/5fe66d475f900b9dce4a691ce5365b5a09fbec69/experiments/identify/access.md) | [Access comparisons](results/access_summary.csv) |
| [Companion controls](https://github.com/BrandeisPatrick/openbench/blob/1d6e2b29920b0e6fc10dd0c30517b71a04526028/experiments/identify/companions.md) | [All references](results/companions.csv), [paired differences](results/reference_gains.csv) |
| [Math transfer and sample size](https://github.com/BrandeisPatrick/openbench/blob/1c30c9c74f5c3b7b654e7b98dcec1fdd7aecce0f/experiments/identify/transfer.md) | [Math transfer](results/math_summary.csv), [150 questions](results/paired_budget.csv) |
| [Equal calls](https://github.com/BrandeisPatrick/openbench/blob/5ee7aac85a1e1b9d83c98e71cf334d9a2dce93c1/experiments/identify/allocation.md) | [Sampling](results/allocation.csv), [expected tokens](results/volume.csv) |
| [Science questions](https://github.com/BrandeisPatrick/openbench/blob/6974bf3f1f730dda63c6d9df1f9cd95725873f92/experiments/identify/science.md) | [Stopping](results/stopping.csv), [science comparisons](results/science.csv) |
