# Matched replication across four Opus releases

**The two planned comparisons passed on 96 fresh problems.** Under a 512-token cap the larger change in coding openings came on the earlier step (4.7 to 4.8). The share of replies with an extractable function fell more on the next step (4.8 to 5). This is a same-project replication with fresh calls to the same service. It tests transfer to new problems under specified prompts.

[Before collection](https://github.com/BrandeisPatrick/openbench/tree/efc9a0ad03b617b3e8731450a52dff72bebf3fe3/experiments/confirm) · [Protocol](protocol.md) · [Problem bank](situations.tsv) · [Decisions](results/decision.json) · [All intervals](results/intervals.csv) · [Paper](https://github.com/BrandeisPatrick/manuscripts/blob/main/openbench/paper.pdf)

## Four planned comparisons

| Quantity on the assigned prompts | Estimate | Adjusted 98.75% interval |
|---|---:|---:|
| D, earlier minus middle coding distance | 22.19 | 16.58 to 27.67 |
| L, middle minus earlier loss of extractable functions | 12.50 pp | 4.95 to 20.05 |
| P, strict minus primary loss on the middle step | 31.25 pp | 22.40 to 39.84 |
| E, middle task-specific change minus the average on either side | −3.96 | −5.06 to −2.85 |

The paired result required **both D and L** to have positive lower bounds. P and E had separate decisions. The [original positive prediction for E](../shift/protocol.md) failed. The new protocol predicted a negative E after seeing that result. The [48-problem transfer test](../delivery/) changed wording, placement and sampling together and missed its own criterion. Its result stands.

We used two draws per prompt. The assigned positions gave 4,608 replies across four releases, three tasks and two instructions per task. Each of four topic strata received 24 new problems. All coding prompts were also sent with the instruction on the opposite side of the problem, adding 1,536 replies. All 6,144 calls completed on December 22, 2026 UTC at an estimated $24.12 in Batch charges. We retained all capped and refused replies.

| Assigned coding prompts | Opus 4.7 | Opus 4.8 | Opus 5 | Opus 5.5 |
|---|---:|---:|---:|---:|
| First definition marker by character 128 | 342 | 105 | 17 | 27 |
| Extracted function | 381 | 371 | 313 | 222 |
| Function in a closed, parseable block | 360 | 336 | 158 | 121 |
| Extra strict passes from adding a missing closing fence alone | 6 | 14 | 57 | 44 |

Counts are out of 384 coding replies per release. The primary parser requires an argument and a value-returning statement. It accepts plain functions and qualifying definitions within unfinished blocks. The strict parser requires the entire closed Python block to parse. Adding only the closing fence would reduce the strict 4.8-to-5 gap from 46.35 to 35.16 percentage points. We never run the programs. A parseable function can still be wrong or incomplete.

The estimated primary losses on the three updates were 2.60, 15.10 and 23.70 points. The first two define L. The last two are difficult to order (middle minus last −8.59 points, descriptive 95% interval −18.75 to 1.82). All four [placement combinations](results/intervals.csv) show positive D and L estimates on the same 96 problems. They reuse replies and cannot count as separate replications.

## How stable is the estimate?

The directional result held across the four placements after pooling both instructions. [Separating them](results/wording.csv) reveals a weaker case. When the first instruction followed the facts, L was 3.65 points (pointwise 95% interval −2.60 to 9.38). All 628 normally completed coding replies on the assigned prompts yielded a function. Of 249 misses, 240 reached the limit and nine were refusals. [These counts](results/stops.csv) cannot tell us what a longer generation would contain.

In the [comparison between the two 96-problem studies](results/panels.csv), D increased by 9.34 units (2.92 to 15.84), L changed by −2.34 points (−10.16 to 5.47) and P by −0.26 (−9.38 to 8.59). We resampled the panels separately within topic, using seeds 22122026 and 22122029. These descriptive comparisons and the wording breakdown followed the planned tests.

## When does block choice matter?

We rescored the same replies after observing the main comparison. [Two additional reading rules](https://github.com/BrandeisPatrick/openbench/blob/83ee0a74fbba79ded6d368b2a10baaa31f0783d2/experiments/confirm/readers.md) use CommonMark fenced blocks and the standard last-pair selection in [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench/blob/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24/lcb_runner/utils/extraction_utils.py#L3-L16). Both apply our own static function test to our own prompts. These are [reader results](results/reader_counts.csv), not benchmark evaluations.

The last-pair result prompted a [controlled comparison](selection.md). We varied only which eligible closed block the parser reads. The first and last selectors use exactly the same list. The [table of gaps](results/selection_contrasts.csv) gives all six rules and their 15 paired differences on each panel. The difference between the first and last gaps was 56.77 points in the initial study, 31.25 on transfer and 55.99 on the matched prompts. The wider intervals adjusted across 63 comparisons exclude zero for these differences, but include zero for the last-block gap by itself on all three panels.

### Check on alternate placements

We then [specified](https://github.com/BrandeisPatrick/openbench/blob/34190dce320cde8171fb9feaed706b1c1bf3941b/experiments/confirm/stress.md) the gap directions and interval rule before applying the two selectors to existing alternate-position replies. These prompts share all 96 problems with the matched study. Other measurements were known. At 512 tokens, out of 384 replies per release, 256 from Opus 4.8 and 21 from Opus 5 contained multiple eligible blocks.

| Measure | 4.8 | 5 | Gap in percentage points | 98.33% interval |
|---|---:|---:|---:|---:|
| First eligible block | 352 | 160 | 50.00 | 42.97 to 57.03 |
| Last eligible block | 98 | 143 | −11.72 | −21.61 to −1.82 |
| First minus last | 254 | 17 | 61.72 | 54.43 to 69.01 |

The [three decisions](results/stress_decision.json) all passed. This is a within-study check using the same problems. The 48-problem [transfer comparison](results/stress_intervals.csv) is descriptive. Asking for code first reduced the difference between reader gaps from 31.25 to 3.125 points at 512 tokens. The original test of individual function extraction on that panel still failed.

- [Reader flags](results/reader_flags.csv) and [selection flags](results/selection_flags.csv) cover 4,608 and 3,456 existing replies. The latter are a subset of the former. The [additional flags](results/stress_flags.csv) cover 1,536 replies including transfer interventions, some already scored by other rules. Across the three audits 5,568 distinct replies were used. No new requests were made.
- The [unsigned distance comparisons](results/reader_order.csv) use a separate 36-comparison adjustment. The [additional checks](results/stress_counts.csv) report first-only, last-only and multiple-block counts for the assigned, alternate, thinking-control and transfer settings. Keep each set of intervals with its own analysis.

### Wording and labels

The [post hoc audit](scope.md) rescored 2,496 existing standard replies. On opposite placements the first and last 4.8-minus-5 gaps were +35.94 and −25.00 points for Code 1 and +64.06 and +1.56 points for Code 2. The difference between the two gaps was positive on 90 of the 96 problems. Only 36 showed both individual directions.

Of 275 disagreements on these replies, 163 rejected blocks could not be parsed as Python. All were unlabeled. In 95 other cases the rejected block contained a direct call by name to a function in the accepted one. We made no claims about whether the call would run. Keeping only blocks tagged for Python changed the pooled last gap to +15.36 points. The first gap remained +50.00. The label requirement removes the reversal at this aggregation level while leaving a substantial difference between rules.

- [Counts](results/scope_counts.csv) and [flags](results/scope_flags.csv) give both selection rules, first-only and last-only counts, and eligibility by number of blocks.
- [Intervals](results/scope_intervals.csv) use convolution of the empirical topic-stratified bootstrap distribution. See [the methods](scope.md) for the difference between this sensitivity check and the primary seeded intervals. The field `k` divides the 0.025 tail probability.
- [Code](scope.py) applies the same function test after selecting a block, including with two published selectors. Neither original benchmark was run. The neutral examples in [the tests](../../tests/test_confirm_scope.py) are synthetic.

### What if a parser skips syntax errors?

A [post hoc fallback](fallback.py) scans from the chosen end for the first eligible block whose full contents parse as Python. It stops there even if no function is present. On the opposite-position prompts, scanning back from the last eligible block gave 201 successes at 4.8 and 152 at 5. Both directions then favored 4.8. The [gap still differed by 37.24 points](results/fallback_intervals.csv) between forward and backward scans. On the standard transfer prompts this difference was 5.21 points. With explicit Python labels required, the transfer difference was 1.04 points.

The primary scanner expects the language label immediately after the opening fence. [Checking 2,835 closed fences](results/fallback_counts.csv) on 2,496 standard replies found no label that would change if leading whitespace were ignored. The reply-level [numeric checks](results/fallback_flags.csv) contain no generated text.

## Reproduce

From the repository root with Python 3.12 and the development dependencies installed, run

```sh
python -m experiments.confirm.analysis
python -m experiments.confirm.boundary
python -m experiments.confirm.diagnostics
python -m experiments.confirm.components
python -m experiments.confirm.readers
python -m experiments.confirm.selection
python -m experiments.confirm.stress
python -m experiments.confirm.scope
python -m experiments.confirm.fallback
```

Only private reconstruction of CommonMark flags needs `markdown-it-py==4.4.0`. All public checks use the existing development environment.

- [Design](design.py) and [request manifest](results/inputs.json) fix the assigned positions, instructions, settings and shuffled order. The [collector](run.py) previews the plan with `python -m experiments.confirm.run`. Ordering and collecting batches are separate, explicit operations. A paid order requires `--submit` with a stage index and a valid budget check. Never repeat an uncertain submission.
- [Measurements](observations.py) generate [reply indicators](results/replies.csv) and [opening measurements](results/openings.csv). The public files omit text and service identifiers. They support recomputation of the statistics. Verifying text extraction requires the private inputs. Running `python -m experiments.confirm.analysis --export` rebuilds those measurements from the private files offline.
- [Analysis](analysis.py) checks [case scores](results/case_scores.csv), [intervals](results/intervals.csv), [counts](results/levels.csv) and [decisions](results/decision.json). Intervals resample complete problems within topic 20,000 times. The family of four uses Bonferroni intervals. Other intervals are pointwise 95% unless labeled. The resampling conditions on these calls.
- [Window check](boundary.py) addresses a preprocessing difference identified during acquisition. The frozen implementation strips whitespace again after truncating to 128 characters. The original implementation trims only before truncation. Applying that original path to the same replies gives D = 22.19 and E = −3.96. See [paired results](results/boundary_intervals.csv), [inputs](results/boundary_inputs.json) and [problem values](results/boundary_items.csv). The interval levels match those of the corresponding frozen statistics.
- [Post hoc checks](diagnostics.py) report [full windows, topics and batches](results/slices.csv), [signs by problem](results/signs.csv) and [further contrasts](results/additional.csv). On 54 problems the two extraction losses tied. Both directional estimates were positive on 29 of 96. A contrast of averages cannot classify individual problems.

## Auditing the opening scores

[Kernel summaries](components.py) reconstruct every 128-character opening comparison. For [coding](results/code_kernels.csv), multiply the sum of two within-release similarities minus twice the corresponding cross-release similarity by 50. For the [three-task calculation](results/task_products.csv), each row gives a three by three matrix. Its entries are inner products between the mean changes for a task under instruction 1 and a task under instruction 2. Multiply the difference between the mean diagonal and the mean of all nine entries by 50 to obtain J. The [decomposition](results/decomposition.csv) uses descriptive 95% intervals. Refer to [the frozen decision](results/decision.json) for the adjusted test.

The row indices for problem, specification, task, update and draw start at zero. Task order is solve, code and rewrite. Update order is 4.7 to 4.8, 4.8 to 5 and 5 to 5.5. `after` is one when the instruction follows the problem. `flip` marks the extra reversed-position requests. In `wording.csv`, instruction labels 1 and 2 correspond to Code 1 and Code 2 and label 0 denotes their difference in after-minus-before changes. All recorded numeric changes in the main analysis use the same scale in both panels.

The frozen code and [tests](../../tests/test_confirm.py) remain at their original content. The supplemental modules and their tests were added separately. The supplementary checks do not alter any decision.
