# Keep each question's predicted interaction

This follow-up is motivated by the [total-count test](magnitude.md). We know the full results of that test and that the three-draw additive rule gives a larger interaction than two-draw Rescue on some observed pools and a smaller one on others. This check is exploratory. We record the following rule before calculating its decisions.

## Conditional likelihood

Use the same five interaction vectors as the comparison allowing three candidates for addition. The five are Rescue (two candidates), addition (two), addition (three), Bonus (two), and the common unit ratio of the three neutral selectors. A question's likelihood conditional on its margins is proportional to w(k) K^k. Normalize separately for every hypothesis and question, then multiply across independent questions. For each candidate compare the arithmetic mean likelihood of the four alternatives with its own. Exclude it at a ratio of 20 or more. Return all remaining groups, counting both additive variants as one group. Always keep ambiguous cases.

Under a true candidate each alternative-to-true likelihood ratio has conditional expectation one. Their average therefore does too. Markov's inequality bounds the probability of excluding the true candidate by 5%. This is a per-experiment coverage argument when a true model is included. It neither promises that a unique decision is likely nor conditions the guarantee on making one.

## Comparisons

1. Replay the exact same 1,024 experiments per selector with 191 stable pools as the previous comparison, including seeds and batch size. Report paired improvements and losses in unique, correct group calls relative to the two-sided total-count test that admits both additive draw counts. Also report the forced conditional likelihood winner by group, breaking no ties across groups. This diagnostic has no 5% guarantee. Count every error. The methods use different decision criteria, so the change cannot be credited solely to the weighting.
2. Keep the decision fixed. Simulate another 1,024 experiments per selector over the other 111 complete OpenR1 rows which contained all four outcomes with the original reference but did not preserve every program decision when the key changed. Use original grades, 16+16 replies per question and PCG64 seed [26122603, i] as indexed previously. Repeat both tests. These rows were screened in the same archive. They are separate rows for a simulation, with no claim of independent problems or unseen training methods.

Neither test estimates the original candidate probabilities from replies. Neither uses the marginal pass rates as evidence for a particular selector. Both still assume that the unmodified distribution over the known candidate pool is uniform and that the menu predicts the actual interaction. Independent within-prompt grade multipliers that preserve the ratio can affect informativeness.

## If the baseline odds are also known exactly

The comparison above uses the pool counts to predict interactions but still treats the empirical distribution of the earlier sample as unknown. We have seen its results. As a separate design check, take the population baseline odds ratio from the known uniform pools as exact. Discard the pre draws entirely and condition only on the two margins of the post table. Score the very same post draws in both panels under these five laws. Use the same mixture threshold and also report the conditional maximum. Count returned observations only, excluding any cost to establish the pools or acquire the labels. This second calculation is justified only if the starting odds used for the proposed laws are independently known. Do not substitute the ratio of sparse sample counts.
