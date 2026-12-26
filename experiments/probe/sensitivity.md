# Is the full-table advantage due to the size of the tests?

This retrospective check follows the [paired simulation](pooling.md). The full-table test flags controls more often than the block test. Retain both original decisions. For a sensitivity comparison, give the block test its entire 5% type I error allowance, conditional on the number of informative blocks. Calculate its rejection probability by direction under every selector.

For t informative blocks let X count positive orientations. Under the null, X is binomial with t trials and probability one half. Reject in each tail up to the largest count cutoff whose null tail probability does not exceed 2.5%. If there is unused probability, reject at the next count with just enough probability to reach 2.5%. For an uninformative table this would give either direction with probability 2.5% each. This deliberately permissive rule is a mathematical comparator only. The deployed scorer continues to abstain when there is no information.

Average these probabilities over the exact joint distribution of X and t from the original block calculation. Use eight blocks per pool. Compare to the full-table simulation at its original, possibly smaller, size. Also report the induced odds ratios for each rule, the source mix and the fraction of pools with one answer in each cell. These checks explain this fixed-pool experiment. No training or new model evaluations are involved.

## A rule outside the four candidates

A subsequent algebraic check suggests that the additive reward M + J produces a negative interaction for every pool of four to eight replies with full support under best-of-two selection. The negative sign is known in advance of this numerical check. Verify this for every integer allocation and the screened pools. Use a sixth PCG64 stream with index 5 and the same 4,096 experiments of 16+16 draws on 191 pools, keeping the original scores. Report the fraction of negative calls separately as an out-of-class challenge. Neither reranker is a training procedure. The simulation checks how often sign-based evidence could mislead beyond the four candidates.
