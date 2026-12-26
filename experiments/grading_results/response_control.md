# Response-level positive control for the frozen detector

This analysis was proposed during manuscript review, **after** the hidden training labels were opened. Its purpose is to measure the behavior of the same classifier on fully specified output distributions. It cannot add any trained-model successes or change the primary decision. The [analysis plan](https://github.com/BrandeisPatrick/openbench/commit/75581a182997a699bfb357ef5a5af66f4783764b) preceded the simulation.

Use the empirical distribution of the 9,216 parent proposals in the study. Each of the 48 original prompts has 128 proposals and each alternate wording has 64. For every prompt and each of Program, Rescue and Bonus, construct two artificial reply distributions.

1. Multiply each proposal's mass by a base raised to its reward. Normalize over the observed proposal slots.
2. Take the best of that many independent draws with replacement, using the same reward. A reward level wins with probability `P(reward ≤ level)^k − P(reward < level)^k`. Split its winning mass equally among the slots with that reward.

The two distribution families occupy the two learning-procedure slots solely to keep the six-label design fixed. Neither involves training. The base and pool size k both take values 1, 2, 4 and 16. At one, every label has the same distribution. Four corresponds to the reward weighting used for SFT. Sixteen gives a stronger change under both operations. These two operations need not have the same effect size.

For each condition, simulate 256 panels. Each has fresh, independent calibration and test samples of 32 original and 16 reworded replies per question and label, plus one independent reference panel from the empirical parent. Use the original six feature groups, weight floors, distance, ordering, abstention rule and trained-target hit criterion without changing anything in response to this analysis. We use the stored collision classes to calculate repeat statistics. The classifier sees no selection parameters. Count binary correct, incorrect and abstentions, forced hits, both classes' hit counts and the number of panels reaching at least 3/4 AI-assisted and 2/2 program-only calls. Do not count the eleven empirical controls in this simulation.

All models here are synthetic selectors on an empirical pool. The evaluation measures sensitivity to how answers are chosen, conditional on those pools. It neither tests whether these laws describe real training nor supplies additional evidence for identifying a historical training stage. A detector can succeed here precisely because it responds to selection. At 256 independent panels, the largest Monte Carlo standard error for a panel success rate is 3.125 percentage points.

## Results on the simulated panels

| k | Hits | Errors | Abstentions | Forced hits | Passing panels |
|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 11 | 1,509 | 821 | 0 |
| 2 | 158 | 10 | 1,368 | 1,081 | 0 |
| 4 | 417 | 6 | 1,113 | 1,305 | 0 |
| 16 | 992 | 0 | 544 | 1,516 | 45 |

Each row contains 1,536 target decisions in 256 panels. With identical distributions at k = 1, a hit merely matches a nominal label. At k = 4, only 44 of 512 program decisions and 373 of 1,024 hybrid decisions earned credit. The 1,305 forced hits show that abstention can hide a difference. Even in the strongest setting, the panel criterion passed in 45/256 cases. These simulations cannot diagnose what the trained models learned.

[All totals](response_control.csv) · [Breakdown by condition](response_cells.csv) · [Code](response_control.py). Reproduce with `python -m experiments.grading_results.response_control`.
