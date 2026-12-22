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

## Can any correction work?

For a single seed, project the change from the first rule to the second onto a common scale. Call these effects x and y at the two test models and t at the calibration model. Orient the scale so t is positive. The no-switch region extends half of t to each side of zero. One offset per size pair can recover all four assignments if and only if **|x − y| < t < x + y**. If the offset already centers the first rule at zero, some symmetric cutoff works only if |x − y| < min(x,y). All inequalities are strict. A boundary tie is unresolved.

The [single-seed math check](results/math_limits.csv) gives an example. The largest MATH-500 effect at 16K exceeds the other two effects combined. Even choosing the best offset after reading the answers gives at most 9/12 on percentage points. On log odds that ceiling rises to 12 for a direct fit. The actual score using the initial models rises from 6 to 10. These are limits of a specific score and rule on observed effects.

To check your own estimates, supply two endpoint effects and one calibration effect in that order. The command assumes a controlled experiment in which both rules were evaluated at each endpoint. In each example the numbers use percentage points.

```sh
uv run python -m experiments.identify.bounds 5.95 1.25 0.7375
uv run python -m experiments.identify.bounds 25.3 10.5 32.2
```

The second example uses the overall refusal decreases under preference training from [Lu, Tang and Cavallaro, Tables 11 and 13](https://arxiv.org/abs/2607.25063v1). The same update produces different responses on two Pythia pretraining branches. Their effects differ by 14.8 points, more than the smaller effect of 10.5. Centering on the supervised checkpoints makes perfect decisions impossible with any symmetric cutoff on this measure. A different offset could work at the supplied OLMo calibration scale of 32.2. [All benchmarks and scales](results/pretraining.csv) use the published three-seed means. These comparisons illustrate the algebra on a different intervention.

The command returns the best count out of four over offsets, the open interval of successful offsets relative to centering on the first rule and the open interval of successful half-widths if the first rule stays centered. A null interval means no feasible value. The fourth result states whether t/2 works with that centering. Results describe point estimates, with no guarantee on new runs.

## Choosing a reference

An exploratory [selection rule](results/reference_choice.csv) chooses the reference whose projection is closest to the midpoint between weighting rules at the labeled calibration size. It uses the same reference role at both test sizes, requiring no target labels. It scored 35/36 at 16K and 34/36 at 8K. The rule can select a teacher and requires 18 calibration references. The comparison also includes the median of all test-side projections and the reference nearest that median. All three rules used the same observed training project.

At 16K the 18 references were [unanimous](results/agreement.csv) on 12/36 targets. They agreed on the correct direction in all 12, including unchanged pairs. Replacing the adaptive student with a fixed alternative leaves 17 eligible references. All 17 still agreed on three of six switches for each alternative. Agreement alone does not demonstrate adaptive training.

## Do other measurements separate the algorithms?

After fitting directly on a fixed rule versus the adaptive rule, [the original accuracy and length score](results/rival_order.csv) puts both switch directions around the unchanged scores in only one of three size pairs for the constant rule, and zero of three for the frozen rule. At 16K, setting a separate best possible offset per pair with the answers in hand gives 7/12 and 6/12, respectively. The early-imitation reference gives 4/12 and 6/12. Always predicting no switch gives 6/12.

The [sensitivity results](results/rival_summary.csv) report every one of six measurements and two limits. Among these, the highest best-offset counts at 16K were 9/12 against constant and 7/12 against frozen weights. With just the two AIME cap rates and no reference, the original unit-versus-adaptive test also mistakes all six switches involving each fixed alternative for switches involving adaptive weighting. These are exploratory comparisons of projections trained on the third size, with one seed for each fixed alternative.

The `best` columns allow a separate optimal offset in each question resample. The `ordered` columns count size pairs in which both projected effects are positive. Each table includes calibration failures, scored as unresolved for the affected pair. In the AIME cap-rate test against the constant alternative, six of 2,000 resamples at 16K and one at 8K had a zero calibration contrast on at least one pair. The `imitator` and `imitator42` rows count agreement with the movement from unit to unequal weights, using three calibration seeds and one calibration seed respectively. The `specific` rows score the direct algorithm contrast.

## External study with different students, teachers and prompts

We applied a related diagnostic to the five-seed means of [Sun et al., Table 11](https://arxiv.org/abs/2609.23697v4). Uniform gives every teacher the same weight on each token. TrustMOPD adapts teacher weights using the current prefix. The authors found aggregate gains from TrustMOPD. We ask whether an observer can tell which student received it. These experiments change the weighting algorithm and the setting. They provide a second application of the calibration idea.

| Change across the test pair | No reference | Initial students | Uniform reference | Uniform reference with Qwen calibration |
|---|---:|---:|---:|---:|
| Family, teachers and prompt source | 2/8 | 3/8 | 6/8 | 8/8 |
| Family and teachers | 2/8 | 4/8 | 5/8 | 8/8 |
| Prompt source | 7/8 | 7/8 | 8/8 | 7/8 |

For each row, the first three scores use the third Sun condition for calibration. Each condition has two prompt mixtures. The Uniform reference uses the other mixture at the same two test conditions. In the [first row](sun.md), the reference reduced false alarms from four to one and improved on the starting models. The final column uses the average Qwen3.5 accuracy change from unit to adaptive weighting in math, code and instruction following. The [24 classifications](results/sun_perturbations.csv) depend on only 12 trained mean vectors that also serve as references.

**Three limits on transfer.** The Qwen math effect alone made identical decisions, including the one error. Each three-domain decision survived the precision of the printed numbers, but each could change under a separate worst-case perturbation of up to one reported standard error per input mean. This is a sensitivity check with unknown correlations. It estimates no probability of error. The same Qwen direction flagged adoption of TrustMOPD in a [label-routing control](results/sun_replacements.csv) where the trainer selected one teacher per prompt.

The [transfer code](sun.py) contains differences in hundredths of a point from Sun's original initial student. The [supplementary checks](sun_controls.py) use standard deviations from Table 11 and contrasts from Table 1. These are new calculations on published numbers. The external comparison was recorded after reading the paper and before calculating the classifications. The subsequent baselines and sensitivity checks followed those results.

## Checks on interpretation

The following diagnostics were added after inspecting the combined-score bounds and the transfer results.

* [One benchmark at a time](results/suite_stress.csv). We recomputed the direct fixed-versus-adaptive contrasts from each suite's success counts with one calibration size. At 16K the constant minus adaptive gaps on LiveCodeBench v6 were 9, 4 and 12 correct responses per 1,050 at 2B, 4B and 9B. Since 9 + 4 exceeds 12 by one, all three pairs admit perfect offsets. The early-imitation reference gave 5/12. Perfect offsets remained possible in 340 of 2,000 paired question resamples. A zero calibration contrast is scored as unresolved. Each row shows both the ordinary matched result and the label-informed optimum. The 7/12 and 6/12 bounds on the combined score are specific to that projection.
* [Moving one mean consistently](results/shared_input.csv). We changed each of 36 Sun domain means by plus and minus one reported standard error, accounting for all appearances of that cell as target or companion. The transferred Qwen score ranged from 19/24 to 24/24, with 59 of 72 changes leaving the count at 23. This finite sensitivity exercise does not estimate a sampling distribution. The profile keys match [sun.py](sun.py). A shift is in percentage points. The three block counts are correct decisions out of eight.

## Could a simpler measurement do the same job?

These [additional comparisons](results/baselines.csv) followed the main analysis. At 16K, using just log mean response length on AIME 2026 with the same companion gave 36/36. It also falsely implicated adaptive weighting on all six switches per fixed substitute. We checked every individual suite. The other five length-only scores ranged from 10 to 33. At 8K the AIME 2026 result fell to 32. These are post hoc checks with labeled calibration runs, 30 questions and 64 draws per question on this exam.

The table reports counts of correct decisions. All length rows use the same early-imitation companion. The capped row uses the two AIME cap rates with no companion. The paired columns compare the combined score with each simpler rule on the same cases and question resamples. At 16K the combined score gained four decisions over cap rates with a central 95% range from −3 to +12. The last columns count directions consistent with a false adaptive attribution on the six switches from or to each fixed substitute.

The panel rows remove the mean of all retained raw scores separately for each size pair. With both switch directions present, each seed's four-score mean equals the midpoint of the two unchanged scores. Removing all adaptive-to-unit switches before centering and scoring reduces the result to 20/27 at 16K. Removing the forward switches instead gives 22/27. The early-imitation companion gives 27/27 in each subset. Both checks reuse known labels to construct the subsets.

## Reproduction

Use Python 3.12 with the development dependencies from this repository. From its root run

```sh
uv sync
uv run python -m experiments.identify
uv run python -m pytest -q tests/test_identify.py
```

The analysis reads only public numerical inputs, checks their hashes and compares freshly generated results with 54 committed tables. It never downloads model weights or queries a model. To save a separate copy use `uv run python -m experiments.identify --export /path/to/empty-folder`. The wider project verifier is `uv run python -m experiments --check`.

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
| [Conditions for successful calibration](https://github.com/BrandeisPatrick/openbench/blob/ea59e92a6ed02057bf018a3b88bf2a457ab0f1f1/experiments/identify/bounds.md) | [Offset geometry](results/math_limits.csv), [resampling difference](results/math_difference.csv), [pretraining](results/pretraining.csv), [reference offsets](results/reference_offsets.csv), [selection](results/reference_choice.csv), [agreement](results/agreement.csv), [training seeds](results/seed_reuse.csv) |
| [Can any offset recover the weighting algorithm?](https://github.com/BrandeisPatrick/openbench/blob/0dd7932aae0678d77eeb0a131afcacc54847ab55/experiments/identify/rivals.md) | [All projected effects](results/rival_order.csv), [sensitivity to measurement and resampling](results/rival_summary.csv) |
| [Transfer to a second study](https://github.com/BrandeisPatrick/openbench/blob/e4a4847c3d680e53b574780372b3e4af50433183/experiments/identify/sun.md) | [Decisions](results/sun_calls.csv), [effect sizes](results/sun_effects.csv), [summary](results/sun_summary.csv) |
| [Alternative explanations for transfer](https://github.com/BrandeisPatrick/openbench/blob/7db9d7576713daab7d2873d1f45b4a846acb3ac7/experiments/identify/sun_controls.md) | [Baselines](results/sun_axes.csv), [sensitivity](results/sun_perturbations.csv), [substitutes](results/sun_replacements.csv) |
