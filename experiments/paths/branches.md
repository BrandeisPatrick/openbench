# Do the right checkpoints match when training time is equal?

This follow-up begins after we have seen the timing scores, including the earlier and later distances on the three Qwen paths, the score reversals, both grade limits and the Opus routing statistics. The nine primary signs were correct, with a reversal on Repeat and an inconclusive interval on the original 2B unit path. The separate timing test therefore missed its criterion. These checks are exploratory. They cannot change its decision.

## Question

Given examples of both unit-weight and adaptive distillation at 160 updates, which one did an 80-update student use? These two procedures share the starting checkpoint, problem mixture, teacher specialists, training seed and checkpoint spacing. This removes the one-third versus one-half schedule difference from the merge comparison. Unlike the timing score this diagnostic uses labeled examples on both sides. Nothing like this is known for Opus.

## Decisions

1. At each Qwen size, assign each 80-update checkpoint separately to the nearer of the two 160-update anchors, using the original mean squared distance in the path study. Orient the gap as distance to the unit anchor minus distance to the adaptive anchor. A positive gap predicts adaptive. Also ask which matching minimizes total distance if explicitly told that one of each must occur. The paired margin is the adaptive target's gap minus the unit target's gap. Its expectation is twice the inner product of the two changes from unit to adaptive. Report raw signs, including ties, along with 95% percentile intervals adjusted over six individual gaps or three paired margins. Use the same paired problem bootstrap as in the path study. Check heading removal, swapped instruction positions and the 48 Repeat problems.
2. At 16K and 8K, repeat with question-level correctness from the same six public suites, weighting suites equally. Remove equal-position products, since evaluation used common sampling seeds. Check the version using all cross-model products as well. In addition to seed 42, test the independent training seeds 43 and 44 at 80 updates against the same seed-42 anchors. Fit no threshold. Use six individual gaps or three pair margins per training seed and cap for the interval adjustments, descriptive only. Include the seed-42 rerun and both fixed approximations (constant and frozen) at every available size. Both alternatives keep their weights fixed throughout training. Count every adaptive label for these controls. They may belong to neither original class. Success only on seed 42 could reflect shared training history.
3. As a reference check replace the 160-update anchors by those from the other two sizes. Compute a margin against each other size and then average them equally for each target. Problems are matched exactly. For the binary correctness comparisons also drop equal-position products across sizes. Report both individual and forced-pair predictions without tuning. A decision that depends on matched size and shared training history is not a general detector.

## Separate path control

For the six 80-to-160 comparisons per panel, report the same turn score H both when the 160-update reference is the actual continuation and when it comes from the other rule. Include the mean and sum merge in the 3-by-3 grid at each size for the text responses. This gives deliberately constructed mismatches. No student switched training procedures mid-run. A score above zero is evidence against the restricted endpoint mixture, never a classifier trained on Opus labels.

All raw replies stay local. Publish only numerical measurements and the full scoring code.
