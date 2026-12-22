# Does the task result require the same situation?

This post hoc check follows the 8B result in test A. We have seen all original task, wording, teacher and control comparisons. We reuse exactly those 34,560 openings, selecting the test openings for the three groups with teachers. This produces no new responses and changes no decision.

## Why swap situations?

If answers to all programming requests start with a code block, an opening can match a specialist's style without requiring the specialist to have seen the same problem. Compare the candidate with all three specialists again after changing the specialists' problem. Preserve the topic, action, specific wording, specialist assignment and all four draws. For each prompt, keep the original score of similarity to the assigned teacher less the mean for the other two. Use the identical three text representations with equal weights. The result can reflect subject matter, repeated phrasing and skill as well as imitation.

## Which comparison?

Within each topic, pair the first and seventh test situations, second and eighth and so on. Evaluate each direction and average the two. This gives 24 disjoint pairs, six per topic. For each of the 15 original comparisons, subtract the swapped score gap from the matched gap. A positive difference means that comparing the same problem adds to the original gap. Use paired bootstrap intervals over the 24 pairs for this subtraction, resampling within topic 10,000 times with the original choice bootstrap and one-indexed ranks 250 and 9,750. The matched and swapped intervals here use these pairs as units. The original analysis resampled individual situations.

Report all eleven nonzero cyclic shifts within topic as a sensitivity check, including the mean of the eleven and the smallest and largest gap. Their mean covers each ordered pair of distinct situations within topic once. Report contributions of each of the three actions and text views to the difference. Do not use these correlated shifts as independent replications or a significance test. We treat all intervals as descriptive. No outcome here can establish the presence or absence of a teacher during training.

In a replication checkout, rebuild with `uv run python -m experiments.evidence.routing.swaps --export` from a complete local opening archive and the original public aggregates. Then use `--write`. To verify all 15 comparisons offline, run `uv run python -m experiments.evidence.routing.swaps` without flags.

- `shifted.csv.gz` contains the signed assigned-specialist advantage for each action and text view, in unscaled units. The case index is zero-based in test order. Offset 0 must recover the original case scores. Offset 6 is the reciprocal swap. Offsets run within each block of 12 cases.
- `swap_inputs.json` links these counts with the original provenance. `swaps.csv` gives point differences and intervals on the same scale as test A. Action and view columns refer to matched minus swapped. `offset_1` through `offset_11` give the gap after each shift.
