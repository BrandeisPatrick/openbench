# Can known candidate pools distinguish Rescue from an additive reward?

We know that both rules give a negative interaction with two candidate draws on the 191 selected rows, and that all 70 admissible small histograms give strictly ordered ratios. The observed median ratios are 0.20 for Rescue and 0.4375 for addition. We have seen the earlier directional results. This simulation is a new, exploratory check of magnitude rather than direction.

## Reference cases

Give the auditor the population counts of all four grade cells in each fixed uniform pool, independent of the draws to be scored. Assume the selector samples twice with replacement and breaks ties uniformly. Compute the interaction K from these known counts for each candidate rule. Test each rule by the conditional law of the total double passes with row weights multiplied by K to the power of the feasible double-pass count. Use the original inclusive two-sided 0.05 cutoff. Keep a group if it passes this test. Report the only surviving group, several, or none. Program only, judge only and unchanged share K = 1 and count as a single group.

Use the same 191 pools, 16 baseline and 16 selected replies per pool, and 1,024 fresh independent simulated trials for each selector. Use NumPy PCG64 streams [26122602, i] for i in ascending order, from zero, in the order uniform, program, judge, Rescue, Bonus, addition and addition with three draws. Do not reuse simulation data from the original comparison. Report the full decision counts for each selector, including ambiguous and empty sets. A wrong unique answer requires rejecting the true hypothesis when it is listed. This controls the unconditional probability of a wrong unique answer, with no guarantee of precision conditional on making a call.

## Stress check

The seventh condition still gives the two grades equal weight. The service samples three answers instead of two. Two-draw assumptions may lead to incorrect calls for Rescue. Score the same seven conditions again allowing either two or three draws for the additive candidate, keeping all other candidates fixed. The additive group then survives whenever either specified version survives. We will report false Rescue calls and any accompanying loss of resolution. Neither set exhausts plausible ways of serving models. This calculation does not estimate the reference law from a few sampled replies, validate a training method or justify assuming known pools for a frontier service.

## Full information benchmark

The preceding control revealed a large number of ambiguous cases. As a retrospective benchmark, suppose the complete grade distribution is known under each of the seven hypotheses with no additional changes to the marginal grade rates. Use maximum likelihood on the 16 selected replies per pool. For each true selection law, bound the error by the sum over its six rivals of the products of the square-root probability affinities. Use upward rounding. This calculation is a bound for a different observer. Its assumptions are strictly stronger than those of the conditional code, which permits unobserved separate factors for each grade. The independently measured baseline is then unnecessary.
