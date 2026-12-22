# When two changes look alike

The preceding [exploratory release comparison](followup.md) matched 9/9 unit-to-adaptive changes at a 16,384-token cap, but also matched 18/18 cap increases on the very same checkpoints and 6/6 fixed approximations. We knew earlier published results on accuracy and lengths and have seen the first comparisons. This follow-up records a new diagnostic before scoring it. We will keep negative and positive outcomes together. No new outputs are collected.

## A crossed test on three held-out sizes

Use the two-by-two table of unit and adaptive training crossed with caps of 8,192 and 16,384 in Li et al. Keep each size and training seed separate. There are four states. For each of the three sizes, hold out all runs at that size during training. From the other two sizes, form one prototype per ordered transition between distinct states by averaging the changes over their six size-by-seed blocks. Add a zero vector for no change. Keep all 12 directions plus zero in the menu, even when testing ordered changes in one direction. Do not supply the names or settings of either test endpoint. Compare predictions with the actual change in weighting (up to adaptive, back to unit, unchanged) and cap (up, down, unchanged). Count success when both directions agree. Two predictions of the same change at different starting levels have the same score.

For each held-out size and seed, test the four single-factor and two simultaneous changes among the six unordered pairs, oriented from unit to adaptive when weights differ and from low to high cap for the cap-only comparisons. Reversing an ordered pair negates its vector and produces no new evidence. The 54 evaluations reuse 36 evaluated endpoints, 18 checkpoints and three specialist pools. Report separate counts for the two types of single change and for both factors changing, split by whether the cap rises or falls.

Compare these representations.

1. **Accuracy.** Six suite changes in percentage points as before.
2. **Length.** Six log ratios of mean response tokens by suite. No stop rate, cap value, model name, absolute endpoint level or token probabilities enter the predictor.
3. **Combined.** Concatenate those two blocks, dividing each by its own root mean squared prototype norm over the 12 non-identity templates at the training sizes. This gives equal scale to the two sources. Leave every suite in the result.

Use Euclidean nearest-prototype assignment. Treat a tie across different directions as unresolved. Also test a simple sign baseline for a cap increase, the mean across suites of the log length ratio being positive. Check the simpler two-way task of distinguishing a unit-to-adaptive change at the higher cap from a cap increase on unchanged weights. Compare with fitting only the two competing prototypes. Count each problem separately with its full denominator.

## Checks on specificity

* At each held-out size apply the full menu to a cap increase on all the other releases in the same data. Exclude the six core configurations at each size. A training change is always a false alarm here.
* Test unit to the two constant approximations at the large cap. A prediction of adaptive suggests that it detects reweighting rather than the algorithm. Also vary training seed within a method, switch to an instrumented rerun, and double student training duration. Keep those tests separate from the matched change pairs.
* Apply the same 2,000 paired problem bootstraps to the full menu. Refit every prototype and scale on every resample. Report ranges as sensitivity to evaluated problems. Repeated endpoints and seeds never count as independent research projects.

The cap is an intentional positive control for a simple inference intervention. Public APIs often expose it directly, so detecting a known setting is not the contribution. We ask how omitting or representing such an alternative changes the risk of declaring a training switch. Results cannot establish recognition of changes to pretraining, hidden inference effort, task mix, or a private endpoint.
