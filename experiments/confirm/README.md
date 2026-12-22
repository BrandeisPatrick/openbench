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

## Reproduce

From the repository root with Python 3.12 and the development dependencies installed, run

```sh
python -m experiments.confirm.analysis
python -m experiments.confirm.boundary
python -m experiments.confirm.diagnostics
python -m experiments.confirm.components
```

- [Design](design.py) and [request manifest](results/inputs.json) fix the assigned positions, instructions, settings and shuffled order. The [collector](run.py) previews the plan with `python -m experiments.confirm.run`. Ordering and collecting batches are separate, explicit operations. A paid order requires `--submit` with a stage index and a valid budget check. Never repeat an uncertain submission.
- [Measurements](observations.py) generate [reply indicators](results/replies.csv) and [opening measurements](results/openings.csv). The public files omit text and service identifiers. They support recomputation of the statistics. Verifying text extraction requires the private inputs. Running `python -m experiments.confirm.analysis --export` rebuilds those measurements from the private files offline.
- [Analysis](analysis.py) checks [case scores](results/case_scores.csv), [intervals](results/intervals.csv), [counts](results/levels.csv) and [decisions](results/decision.json). Intervals resample complete problems within topic 20,000 times. The family of four uses Bonferroni intervals. Other intervals are pointwise 95% unless labeled. The resampling conditions on these calls.
- [Window check](boundary.py) addresses a preprocessing difference identified during acquisition. The frozen implementation strips whitespace again after truncating to 128 characters. The original implementation trims only before truncation. Applying that original path to the same replies gives D = 22.19 and E = −3.96. See [paired results](results/boundary_intervals.csv), [inputs](results/boundary_inputs.json) and [problem values](results/boundary_items.csv). The interval levels match those of the corresponding frozen statistics.
- [Post hoc checks](diagnostics.py) report [full windows, topics and batches](results/slices.csv), [signs by problem](results/signs.csv) and [further contrasts](results/additional.csv). On 54 problems the two extraction losses tied. Both directional estimates were positive on 29 of 96. A contrast of averages cannot classify individual problems.

## Auditing the opening scores

[Kernel summaries](components.py) reconstruct every 128-character opening comparison. For [coding](results/code_kernels.csv), multiply the sum of two within-release similarities minus twice the corresponding cross-release similarity by 50. For the [three-task calculation](results/task_products.csv), each row gives a three by three matrix. Its entries are inner products between the mean changes for a task under instruction 1 and a task under instruction 2. Multiply the difference between the mean diagonal and the mean of all nine entries by 50 to obtain J. The [decomposition](results/decomposition.csv) uses descriptive 95% intervals. Refer to [the frozen decision](results/decision.json) for the adjusted test.

The row indices for problem, specification, task, update and draw start at zero. Task order is solve, code and rewrite. Update order is 4.7 to 4.8, 4.8 to 5 and 5 to 5.5. `after` is one when the instruction follows the problem. `flip` marks the extra reversed-position requests. In `wording.csv`, instruction labels 1 and 2 correspond to Code 1 and Code 2 and label 0 denotes their difference in after-minus-before changes. All recorded numeric changes in the main analysis use the same scale in both panels.

The frozen code and [tests](../../tests/test_confirm.py) remain at their original content. The supplemental modules and their tests were added separately. The supplementary checks do not alter any decision.
