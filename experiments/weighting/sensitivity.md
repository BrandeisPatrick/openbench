# Paired checks after seeing the projections

We chose these comparisons after inspecting the [planned analysis](protocol.md) on the published records. They are descriptive. They leave the original six decisions unchanged.

1. Hold the seed-42 target fixed. Subtract the DN versus Label projection using the other two sizes from the projection using the matching size. This directly pairs the two references across all three target sizes.
2. Use the same-size references for the 2B and 4B models. These are the sizes with the full two-by-two comparison at seed 42. Label has unit weights. The math-only setting doubles math. The instruction-only setting reduces instructions to one quarter. The joint setting does both. The code weight stays at one.

For the second check report five paired comparisons. Subtract math alone from instruction alone. Subtract instruction alone and math alone separately from the joint setting. Subtract both single-change projections from the joint projection, all relative to Label, to measure the departure from additivity. Finally, subtract instruction alone from the adaptive rule. Average the two target sizes equally in each resampled comparison. The question here is which changes reproduce the item pattern under this score, separate from measuring overall accuracy.

Use the original paired resamples and report all six checks at both caps. Include ordinary 95% intervals and a conservative set of intervals across the twelve entries using one-based ranks 41 and 19,959 of 20,000. These cannot correct for the choice of questions to investigate after seeing the data. The two caps and these alternative contrasts share training runs.
