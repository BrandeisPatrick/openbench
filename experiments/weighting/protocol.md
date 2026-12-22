# Does a change repeat on the same questions?

This is a separate exploratory reanalysis of [Li et al.](https://arxiv.org/html/2609.35347v1), using [their public numerical records](https://github.com/LiXin97/DN-MOPD/tree/7a973203a765f6d54ec6e5457debd5015f90b667/reproduce). We have read their scores, reported contrasts, multiplier summaries and control results. We have checked the data schema and question counts. We have not examined the item-level associations specified below. This test is separate from the [new opening experiment](../replication/protocol.md), whose results we have not examined. We make no model calls for this analysis.

## Motivation

Domain-normalized distillation (DN) and ordinary label-routed distillation (Label) use the same base, training prompts and three teachers at each Qwen3.5 size. Both choose a specialist by the training domain. DN recomputes the weight of each domain from the spread of the feedback in each batch. Label uses unit weights. Li et al. report better mean scores for DN. Here we remove every benchmark mean. Does the pattern of *which questions improve* repeat across training seeds? Does it transfer across model sizes, and can it distinguish adaptive weighting from simpler fixed weights?

## Data

Use all 1,243 test questions in the authors' six suites. AIME 2025 and 2026 each have 30 questions with 64 draws, LiveCodeBench v5 and v6 have 167 and 175 with six, and IFEval and IFBench have 541 and 300 with sixteen. Use the fraction graded correct, in percentage points, with no filtering. Keep the evaluation cap at 16,384 tokens for the main analysis, matching the authors' main tables. Repeat at 8,192 as a sensitivity check. Both caps concern the same training runs. Each size has one specialist pool. Evaluation uses a common generation seed. The paper's three training seeds vary the student with the specialist pool held fixed.

The 80-update pairs are the paper's seed 42 (`s_mdnorm`, `s_route`) and seeds 43 and 44 (`ctl_dnorm_s*`, `ctl_observe_s*`). As in the paper, the instrumented Label students record multipliers without applying them. Use the extra instrumented seed-42 Label run only as a control. The reference uses two *other* student seeds. There are no shared student checkpoints between a target comparison and its reference. No teacher replies, model weights or textual answers enter this analysis.

## Estimator

Take the seed-42 DN student as the target. For each question form two references.

1. **Same size.** Average DN minus Label over seeds 43 and 44 at the target size.
2. **Other sizes.** Average DN minus Label over the same two seeds at each of the other two sizes, then average those sizes equally.

For a given target and reference, let x be the reference change and y the difference between the target DN and an alternative. Subtract the corresponding suite mean from x and y. Let E average questions within suite, then the six suites equally. The score is E(x y) divided by sqrt(E(x²)). Report zero reference variation as undefined and stop the comparison. A score of +1 means one percentage point more target gain per standard deviation of the reference change in this linear projection. It is invariant to adding a constant within any suite. It need not imply any mean improvement. Average these coefficients equally over the three target sizes.

Use three alternatives at seed 42. The first is Label. The second fixes the weights of mathematics, code and instruction feedback at (2, 1, 0.25) throughout training (`ctl_fix21q_s42`). The third freezes the initial batch's weights for each model size (`ctl_fixcal_s42`). A direct comparison of DN with each fixed alternative removes the common Label baseline. We ask whether an item pattern can distinguish an adaptive calculation from a fixed approximation. Neither of the first two reference constructions uses the specialist outputs, but both require examples of a documented training change and identical evaluation questions.

## Uncertainty and interpretation

Draw 20,000 paired bootstrap samples. In the suite order above, use NumPy PCG64 seed 2026122207 to generate one matrix per suite, rows indexing replicates and columns indexing reselected questions. Share indices across sizes, seeds, comparisons and caps. Recompute centering, reference scales and coefficients in each replicate. Give ordinary two-sided 95% percentile intervals (ranks 500 and 19,500). The six main estimates, two reference choices by three alternatives at 16,384 tokens, also have descriptive Bonferroni intervals at ranks 83 and 19,917. The intervals are conditional on the published outputs, training runs and evaluation settings.

Check each main estimate for a positive lower adjusted endpoint and positive estimates at all three sizes. For DN against Label, also require positive pooled estimates when holding out each of seeds 43 and 44 in turn and constructing the reference from the two remaining seeds. Treat values within 0.000001 points of zero as zero. Report a successful distinction from both fixed rules only if the DN versus Label test and both direct comparisons pass under the same reference choice. A negative result does not establish equivalence. There is no claim of a causal effect in another project.

## Additional checks

- With the same references from seeds 43 and 44, project the instrumented Label rerun minus ordinary Label and each fixed student minus ordinary Label. Show the two single-component controls at 2B and 4B, which change only mathematics to 2 or only instructions to 0.25. These have no 9B counterpart.
- Show per-size, per-domain and leave-one-domain-out estimates for each main comparison. In these estimates, recompute the standard deviation over the included suites. Show all held-seed results and the lower evaluation cap. Use no descriptive check to reverse a main decision.
- These projections condition on the same questions and shared evaluation procedure. Repetition may reflect shared task difficulty, truncation or changes in general competence. A fixed rule with the same projection would undermine a claim of specificity. The comparison cannot distinguish all training procedures or establish what happened inside a closed model.
