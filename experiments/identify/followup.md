# Exploratory checks after inspecting the planned reanalysis

We have already seen all [planned](protocol.md) results, including the 8/9 single-teacher classifications, 16/18 binary weight classifications, six adaptive calls on fixed alternatives, nine changes from the shorter cap and the tuning comparisons. The following checks use the same runs. They cannot supply new training replications.

## Which level of detail is recoverable?

Apply each procedure to the three sizes, leaving the test size out including all seeds, at 16,384 or 8,192 tokens. A third diagnostic concatenates both measurements. All features are six accuracy changes (twelve when concatenating) unless specified otherwise. Use the existing Euclidean classifier. Report class counts and balanced accuracy, the equally weighted class recalls.

* **Emphasis.** Reinterpret the original binary unit/adaptive prediction as unit versus differential weights, scoring the fixed (2, 1, 0.25) and frozen approximations as differential. The model still learns only on unit and adaptive runs. Also train a version with both approximations in the second class.
* **Mechanism.** Give the classifier both fixed approximations as a separate third class. In a separate two-class problem, distinguish those fixed alternatives directly from the adaptive method, including a check with just student seed 42. Do we get a useful detector once we train it on the previously missing alternatives?
* **A cheap explanation.** For single-teacher attribution try naming the domain with the largest mean gain over its two suites, without any fit. For the four original menus permute class labels within each size, moving all seeds together. Refit and count label assignments that match or exceed the observed number correct. These are finite reference counts, not randomized treatment tests.

At 2B and 4B the published runs form a two-by-two grid of constant math weights 1 and 2 and constant instruction weights 1 and 0.25, with code weight 1. Measure the signed decision margin for the original binary rule, using squared distance to unit minus squared distance to adaptive. Attribute the change in margin to each factor by averaging the two orders of applying the factors. Divide both by the squared distance between centers. These are model-specific arithmetic decompositions on one student seed, not treatment-effect estimates for future runs.

## Could a release pair mislead us?

Without the initial checkpoint, compare a change between two endpoints with zero and with a template of the unit-to-adaptive difference at the other two sizes averaged over three training seeds. Fit at the large cap. Test that switch, the six fixed alternatives, ordinary seed changes, same-seed reruns, continuation from 80 to 160 updates, and a change of generation limit in each direction with unchanged weights. Call a switch only if the change is closer to the adaptive template than to zero. This is an illustrative two-way choice. Earlier and later releases can have different pretraining and other changes outside the menu. No observed frontier version pair is a known parent and descendant here.

## Practical diagnostics

* Simulate the original scale of 150 questions (25 per suite). Draw without replacement from available questions, maintaining pairs across models. At one, two, four and six draws per question, sample without replacement from the empirical counts via independent hypergeometric draws per question and checkpoint. Also use all available draws on the selected questions. Keep the other sizes' estimates at full precision. Recalculate target accuracy differences, preserving the same sampled initial checkpoint across updates. Repeat 2,000 times at the main cap. Within-repetition correlations from the evaluation service cannot be inferred from these summaries.
* For the tuning decision and forecasts, repeat the entire fitting, choice and target evaluation on the same 2,000 paired problem bootstraps as the main analysis. Report descriptive 95% percentile intervals for the regret, advantage over baselines and differences in forecast error. The hindsight comparator reselects its winner on each resample.
* Re-evaluate the 48-problem opening comparisons after resampling problems within each topic. Compare the six paired orderings for student versus merge with classifying each update separately. Replacing the sum by the mean at all three Li sizes exposes dependence on merge construction. Use a separate fixed seed. Use the earlier three-rule comparisons unchanged.
