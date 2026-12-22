# Would 150 questions preserve the ordering?

This retrospective design check follows the [full projections](protocol.md), [paired checks](sensitivity.md) and [draw-position analysis](positions.md). We have seen those results. We use only the public grade differences from Li et al. No new questions, training runs, model outputs or paid inference enter this calculation. It changes none of the conclusions under the earlier rules.

## One simulated evaluation

Use the main 16,384-token evaluation of the same seed-42 students. Sample 25 questions without replacement from each of the six suites, making 150 in total. Sample four distinct response positions per question. Use the same positions across the target models and sizes. This represents 600 answers per target checkpoint. Construct the DN-minus-Label reference from training seeds 43 and 44 using **all remaining** positions for each question. This leaves 60 math, two code and twelve instruction samples per question per reference checkpoint. The reference requires additional prior evaluation. The calculation does not estimate the cost of building it.

Pair a second version using all 1,243 questions and the same four sampled target positions per question. This comparison changes the number of questions at a common target sampling depth. Center both changes separately in each suite. Weight suites equally and recompute the reference scale across those centered values, as in the original projection. Report each model size plus an equal mean of the size-specific slopes. Compare references at the same size and from the two other sizes. Use the same questions, caps and positions throughout a replicate.

## Summaries

Run 5,000 replicates using NumPy PCG64 seed 2026122218. Iterate through suites in the order in the [protocol](protocol.md). For each suite draw one random key per replicate and question, keeping the 25 smallest in each replicate. Next, in blocks of 50 replicates, draw one key per replicate, question and sample position in that order and use the four smallest keys for each target. The remaining reference positions have no overlap by index with those four positions. A common generation seed still precludes claiming independent sampling.

Measure the fraction of evaluations in which the adaptive student ranks above Label, above each fixed alternative, and strictly above all three. Compare Common versus Label and the Label rerun versus Label. Values within 0.000001 points of zero count as ties and do not meet a strict ordering. A reference with no variation is undefined and invalidates the check. Report medians and the central 95% of the sampled slopes for each pair. These are descriptive ranges conditional on the published items and grades. We do not use another confidence test inside the subsamples.

A positive rank alone is weaker than the main rule. These fractions describe sign stability on a fixed collection. Estimating power or false-alarm probabilities for future releases would require additional assumptions. The 5,000 selections overlap. They cannot measure variation from new training, new questions or unobserved model releases. A 150-question sample from these benchmarks need not resemble 150 science problems.
