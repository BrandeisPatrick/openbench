# What does an outside observer need?

The [cross-size challenge](lineage.md) exposed a failure. On 36 comparisons with the same weighting rule the combined classifier always inferred a switch. With a corresponding pair of starting checkpoints, the number of false alarms fell to 9. This extension is exploratory. It tests the limits of that subtraction on additional tasks and compares alternatives that require less access. The earlier results and summaries of model behavior are known.

## A common evaluation limit

In practice an experimenter can set the external token cap. Keep it at 16,384 for both endpoints. The comparison is between two sizes, from smaller to larger, and the remaining size supplies all templates. Evaluate all ordered combinations of the labels in each of the four [original problems](protocol.md). Use the same seed at the two endpoints. For single teacher, integration and routing this means nine combinations per size pair, three unchanged. For weighting this means four combinations per seed per size pair, two unchanged. Keep the intervention problem fixed. A prediction can indicate no switch, or the exact direction of a change, for example math to coding. These are constructed comparisons of independent endpoints, not paths through one training run.

Use the following five representations.

1. Six suite accuracies and six log mean lengths.
2. Subtract the mean across suites within each channel, removing an overall level difference.
3. Replace each endpoint with its 16,384 minus 8,192 response, using the same six accuracy differences and six log ratios. This changes the inference setting on each checkpoint without a second model.
4. Subtract the corresponding initial model at each size.
5. Subtract the corresponding annealed-injection student at each size. This last model uses a common named recipe across sizes and does not participate in any of the four prediction menus. This represents the strong assumption that equivalent companion models are available.

Fit the mean of each class at the training size. Use its ordered differences for each possible switch, scaling channels by their respective root mean squared norms across non-identity templates. Include a zero template representing no change. Baseline and companion corrections cancel in the training contrasts. Do not supply test-size labels to the nearest-template rule. Report unchanged specificity, correct switch direction among changed pairs and the equally weighted average of those two recalls. Count ties as unresolved. Retain the simple no-change rule (50% on the balanced measure). Apply the same question bootstrap, paired across the five approaches. For the weighting problem also subtract a companion which switches from unit to adaptive, or vice versa, on another student seed (cycle the three seeds in order). This is a stress test of violating the stable-companion assumption.

## Other model families, different observations

Use the six student/merge pairs in three projects from the opening study. Each group has a corresponding starting model. Form every cross-project pair of sizes, with projects ordered Wu, SmolLM3, Li, for 11 pairs. The entire unused project supplies both templates for the switch and zero supplies the null. The repeated model endpoints are shared. There are only three project holdouts. Use the six candidate-only opening statistics from the main analysis (two per task), with or without subtraction of each corresponding parent. As a third alternative remove each feature's mean across tasks. Average over training sizes equally, and use squared Euclidean distance in these six common units. Compare the two unchanged and the two switched combinations per pair. Repeat with the Li arithmetic mean replacing its sum in both fitting and evaluation, and resample the 48 problems by topic as in the [earlier check](followup.md).

A method useful only with observed initial checkpoints does not establish recovery for a closed API. The text and graded outcomes come from distinct tasks but share some models. These tests cannot isolate a pretraining change.
