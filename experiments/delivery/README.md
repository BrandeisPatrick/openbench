# Python function extraction under a fixed budget

## Did the initial gap repeat on 48 different problems?

**The prespecified replication failed.** The initial 4.8-to-5 gap was 15.89 percentage points on 96 problems. With 48 different problems and two different coding instructions, the gap fell to 3.125 points under the same cap. The adjusted interval includes zero. The [protocol](https://github.com/BrandeisPatrick/openbench/blob/20a969802550807d0e11307510b942d468d42aaa/experiments/delivery/protocol.md), prompts, order and decision code preceded the new requests. All 1,536 follow-up requests returned results. One Opus 5 refusal counts as a failure.

| Opus | 512 standard | 512 code first | 1,536 standard | 1,536 code first |
|---|---:|---:|---:|---:|
| 4.7 | 96 / 89 | 95 / 94 | 96 / 86 | 95 / 94 |
| 4.8 | 96 / 93 | 96 / 96 | 96 / 95 | 96 / 96 |
| 5 | 93 / 75 | 96 / 93 | 96 / 96 | 96 / 96 |
| 5.5 | 86 / 65 | 96 / 90 | 96 / 96 | 96 / 94 |

Each cell gives two counts out of 96, **extracted / extracted in a closed parseable code block**. The first is primary. At 512 tokens with the standard request, all three extra misses on Opus 5 came from two situations. The prespecified 4.8-minus-5 gap, its reduction with the code-first instruction and its reduction with a larger budget were all 3.125 points, with 98.33% intervals [0, 9.375]. None met the positive-lower-bound rule. The other three settings yielded 96 of 96 at both releases. These observations cannot establish equivalence. In the secondary closed-block check, the gap shrank from 18.75 points to 3.125 with the code-first instruction at 512 tokens.

The [paired checks](results/paired_counts.csv) record only two unequal problems for the primary comparison and give an exploratory two-sided sign-flip probability of 0.50 under symmetry of the paired differences. The [comparison of panels](results/comparison_panels.csv) provides an extra check on the number of draws and instruction placement. It resamples the two problem sets independently within topics. The panels differ in problem content, wording, placement and sampling, so we cannot attribute their difference to just one factor.

- [Every response indicator](results/heldout_items.csv), [cell estimates](results/heldout_levels.csv), [contrasts](results/heldout_gaps.csv), [decision](results/heldout_status.json) and [acquisition hashes](results/heldout_inputs.json).
- From the repository root run `uv run python -m experiments.delivery.heldout` to verify the plan, all public numbers and the extra checks offline. The optional `--write` rewrites only the two exploratory diagnostic tables. `uv run python -m experiments.delivery.run` previews the exact schedule without a network call.
- A new paid replication requires an authenticated ant CLI profile, model availability and a cost check. Only `--submit` on the run module creates a paid batch. The `--collect` option retrieves that job. The command guards against duplicate orders by reserving the run directory. Custodians with the private records can regenerate tables via `uv run python -m experiments.delivery.assess --panel heldout --export`. The observed 1,536 requests added $6.76 at posted Batch rates.

## Discovery on the original 96 situations

In the [six-release comparison](../shift/) we noticed that the number of closed Markdown code blocks dropped sharply. Closure alone can conceal a function which is complete inside a reply cut off during a later example. We therefore parsed the visible text without executing any generated code.

| Opus | Started with a code fence | Reached cap | Closed fenced block | Parseable function with an argument and return value |
|---|---:|---:|---:|---:|
| 4.5 | 384 | 0 | 384 | 384 |
| 4.6 | 369 | 0 | 380 | 384 |
| 4.7 | 289 | 60 | 364 | 382 |
| 4.8 | 90 | 152 | 359 | 378 |
| 5 | 2 | 279 | 182 | 317 |
| 5.5 | 1 | 305 | 159 | 274 |

Counts are out of 384 replies per release. Every row uses the 512-token cap. Code block closure uses matching fence lines. The [parser](parse.py) also accepts unfenced definitions and a parseable function before a cut-off. This structural check can count a helper, an early return or an incorrect calculation. The seven refusals for Opus 5 remain in the denominator.

The exploratory difference between 4.8 and 5 was 15.89 percentage points [11.20, 20.57] for extraction and 46.09 [39.06, 52.86] for fence closure. These outcomes were selected after seeing the study. [Levels](results/discovery_levels.csv) and [paired gaps](results/discovery_gaps.csv) use the 96 situations as sampling units. The extra settings on a 24-situation subset (96 replies each) bring the [reused total](results/discovery_items.csv) to 2,496. This analysis adds no model calls.

From the repository root, `uv run python -m experiments.delivery.assess` recomputes the statistics offline. Only a custodian with the original private outputs can run the parser anew using `--export`. The [protocol](protocol.md) separates discovery from the subsequent controlled test.

## When do the two changes occur?

[Paired differences across releases](results/transition_checks.csv) use the same situations in all endpoints. For a definition with a return expression, the loss was 1.04 percentage points from 4.7 to 4.8 and 15.89 from 4.8 to 5. The later loss, from 5 to 5.5, was 11.20 points. Comparing the last two losses directly gives 4.69 points with an interval of −3.91 to 13.28. For the coding prompts alone the change in openings measured by same-prompt distance was 12.85 points greater on the earlier of the first two steps. The timing therefore differs even when we hold the task fixed.

All differences in the table use earlier minus later. Positive values for the function outcome indicate a loss. J and same-prompt distance are symmetric. `favorable` credits every refusal as a hypothetical extraction. `matched24` compares adaptive and disabled settings on the same 24 situations. Intervals are pointwise, with entire situations resampled within topic. The exploratory comparisons reuse the original responses. Run `uv run python -m experiments.delivery.timing` to check them.

## Audit of the extraction rule

Two independent AI readers using the same underlying model reviewed the paper and 64 capped replies. We hid release labels and parser outcomes from the readers, gave each a different ordering, and asked whether the visible response contained an apparently complete parameterized function for the requested problem with a return value on its main path. A later incomplete demonstration did not count against it. A mere helper or exceptional return was insufficient. The readers saw the manuscript before the response packets and knew the overall results. This audit is separate from human verification or execution tests.

For each of 4.7, 4.8, 5 and 5.5 we sampled respectively 1, 6, 15 and 10 replies in each extraction stratum among capped replies. Within stratum we sorted by a deterministic digest of the public cell key (see [sampling code](inspection.py)). The readers agreed on 64 of 64 and agreed with the parser on 62. Both discrepancies were parser successes on 5.5 that ended in partial identifiers. The [stratified counts](results/review_sample.csv) cannot be read as an overall error rate. No uncapped reply was sampled. The public check verifies the sample sizes and stratum totals. The judgments themselves require access to private text.

The [truncated-name check](results/cut_summary.csv) screens all capped parser successes in these four releases for a reply ending in a returned identifier that is a strict prefix of a longer argument or assigned name and is itself absent from those names. This heuristic does not certify complete code. Discounting all eight flags changes 4.8 and 5 from 378 and 317 to 377 and 315 extractions. The final column discounts **every** such final identifier, even a defined one. Run `uv run python -m experiments.delivery.inspection` to check the aggregate calculations.

## What the second extraction rule changes

We [rescored the same replies](results/reader_exclusions.csv) to separate a missing qualifying function from a function outside a closed parseable block. Under the standard request and 512-token cap, the stricter rule excludes an additional 20/384 at 4.8 and 141/384 at 5 on the first panel. On held-out problems it excludes 3/96 and 18/96 respectively. All 21 extra exclusions on the second panel hit the cap, and 20 had no closed fence pair.

Paired within problem, the extra loss attributed to the update by the stricter rule is **31.51 percentage points** [25.52, 37.50] on the initial panel and **15.63** [7.29, 25.00] on held-out problems. The [secondary contrasts](results/reader_comparisons.csv) use pointwise 95% intervals. In these files `primary` denotes structural extraction and `penalty` denotes strict minus structural loss. The contrast comparing the selected step to its neighbors changes from +9.77 [3.52, 16.02] for structural extraction on the first panel to −0.52 [−7.29, 7.81] on the second. These are post hoc descriptions. The prespecified replication decision is unchanged. Reproduce with `uv run python -m experiments.delivery.readers`.

[Eight constructed examples](examples.json) show how the two readers handle unclosed fences, unfinished demonstrations, a broken expression, a partial identifier, a helper, a guard clause, a plain function and incorrect arithmetic. All use a hypothetical request for a subtotal from price and count. They are synthetic tests, not outputs of any release. Run `uv run python -m pytest tests/test_delivery.py` to reproduce the labels without executing the snippets.

## Which release changes stand out?

These checks use existing replies and are exploratory. They leave both prospective tests unchanged.

[All pairwise comparisons](results/step_order.csv) cover the five adjacent updates of the first study for each of three outcomes in Figure 1. Compare updates only within the same measure. Each row subtracts the second named step from the first. We sampled the same 96 problems with replacement within topic for all 15 estimates. The 500,000 replicates use NumPy's default generator with seed 22122026 and linear quantiles at tails of 0.025/30. This extends the original stream for a separate check with smaller tail probabilities. The Bonferroni adjustment covers the 30 comparisons here. It cannot account for selecting these measures after observing results.

Eliminate an update if a paired adjusted interval puts another update strictly higher. The remaining candidates for the largest three-task change consist of 4.7 to 4.8 alone. For coding-only opening distance they are 4.6 to 4.7 and 4.7 to 4.8. For function extraction loss they are 4.8 to 5 and 5 to 5.5. This calculation concerns the pooled 128-character comparison. See also [placement](../shift/results/placement.csv) and [length sensitivity](../shift/results/length_sensitivity.csv).

[Matched changes across both problem sets](results/step_comparisons.csv) use the four common releases under the standard request at 512 tokens. Loss is the decrease in the fraction meeting a criterion, in percentage points. The definition marker is measured at 128, 256 and 512 visible characters. Strict extraction and primary extraction both score the entire response. All paired differences and intervals in this table are pointwise, using the original 20,000 draws. For the primary transfer decision use the [adjusted test](results/heldout_gaps.csv).

The first study also supports a symmetric distance for each binary indicator using the equality kernel. With two draws per identical prompt this is 50 times unbiased squared MMD. The respective function distances are 0.52, 8.07 and 8.07. This differs from the signed loss and can be negative on individual problems. The one-draw follow-up cannot estimate this distance. Run `uv run python -m experiments.delivery.steps` to check both tables offline.
