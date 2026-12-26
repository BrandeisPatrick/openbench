# Response-level positive control for the frozen detector

This analysis was proposed during manuscript review, **after** the hidden training labels were opened. Its purpose is to measure the behavior of the same classifier on fully specified output distributions. It cannot add any trained-model successes or change the primary decision. The analysis below is recorded before running the control.

Use the empirical distribution of the 9,216 parent proposals in the study. Each of the 48 original prompts has 128 proposals and each alternate wording has 64. For every prompt and each of Program, Rescue and Bonus, construct two artificial reply distributions.

1. Multiply each proposal's mass by a base raised to its reward. Normalize over the observed proposal slots.
2. Take the best of that many independent draws with replacement, using the same reward. A reward level wins with probability `P(reward ≤ level)^k − P(reward < level)^k`. Split its winning mass equally among the slots with that reward.

The two distribution families occupy the two learning-procedure slots solely to keep the six-label design fixed. Neither involves training. The base and pool size k both take values 1, 2, 4 and 16. At one, every label has the same distribution. Four corresponds to the reward weighting used for SFT. Sixteen gives a stronger change under both operations. These two operations need not have the same effect size.

For each condition, simulate 256 panels. Each has fresh, independent calibration and test samples of 32 original and 16 reworded replies per question and label, plus one independent reference panel from the empirical parent. Use the original six feature groups, weight floors, distance, ordering, abstention rule and trained-target hit criterion without changing anything in response to this analysis. We use the stored collision classes to calculate repeat statistics. The classifier sees no selection parameters. Count binary correct, incorrect and abstentions, forced hits, both classes' hit counts and the number of panels reaching at least 3/4 AI-assisted and 2/2 program-only calls. Do not count the eleven empirical controls in this simulation.

All models here are synthetic selectors on an empirical pool. The evaluation measures sensitivity to how answers are chosen, conditional on those pools. It neither tests whether these laws describe real training nor supplies additional evidence for identifying a historical training stage. A detector can succeed here precisely because it responds to selection. At 256 independent panels, the largest Monte Carlo standard error for a panel success rate is 3.125 percentage points.
