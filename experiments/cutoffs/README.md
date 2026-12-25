# Can a cutoff identify a post-training method?

**On this panel the answer is no for the equally weighted score.** We allowed the cutoffs to depend on every test label. Calling even one merge or distilled student correctly required calling at least four of 13 controls a merge or a student. No new model replies enter the study. This is a retrospective test of a fixed score.

[Paper](https://github.com/BrandeisPatrick/manuscripts/blob/main/post-training/paper.pdf) · [Earlier decision rule](../paths/prediction.md) · [Scope and analysis order](protocol.md) · [Inputs](results/inputs.json)

## The decision

We reuse the [held-out predictions](../paths/results/predictions.csv.gz) made on the [Prior panel](../evidence/routing/). A single ensemble fitted on three sizes in the [Qwen3.5 study](../replication/) assigns two scores for merges and two for multi-teacher on-policy distillation. From the sum for distillation subtract the sum for merging. Each of 20 other checkpoints contributes 48 problems, three tasks, two wordings per task and four draws per wording. There are 23,040 replies. Only the first 128 normalized characters enter the predictors. They see no teacher replies.

The [roster](../evidence/protocol.md) supplies four students, three merges, four parents, three models trained with mixed reinforcement learning and six supervised, preference or final reinforcement learning checkpoints. The last 13 are outside the two specific final interventions. We make no claim about whether a model ever encountered synthetic data. A false alarm is a method call on one of these 13. Wrong labels on the seven targets are counted separately.

* [Scores](results/scores.csv) use integer outputs in units of 1e-8. The total is divided by 1,152 and by 100 million. Each task mean uses 384 replies. Higher scores favor students. The four largest scores belong to controls. The lowest merge ranks sixth, above four controls and one student. [Per-target lower bounds](results/blockers.csv) also use the earlier adjusted bootstrap endpoints as a separate sensitivity check.
* [All decisions](results/cuts.csv) call a lower tail merges and an upper tail students, abstaining elsewhere. Each tail can be empty. There are 231 ways to do this on 20 distinct ordered scores. The [minimum number of false alarms](results/frontier.csv) for one to six correct calls is 4, 4, 6, 10, 11 and 13. Seven is unattainable. Orientation −1 reverses the score. Its minimum for one correct call falls to one. With the [matching parent](results/parent.csv) as the baseline, the score rises on all four students and all three merges.
* [Reweighting tasks](results/dominance.csv) can give at most one correct call with no false alarms and no wrong labels. Even with oracle access to the labels this holds for **all** common nonnegative weights summing to one, averaging the wordings equally. The SmolLM3 parent is below every merge on all three tasks. A control exceeds each of two students on all three tasks. A control also exceeds the midpoint of the two remaining students on all three tasks. The 8B student ranks first on rewriting, attaining the bound. The table gives signed integer differences before division by the listed divisor, 384 and 100 million.
* [Independent search over task weights](geometry.py) clips the simplex by strict ranking constraints, using integer coordinates. [Panel perturbations](results/sensitivity.csv) include omitting each problem or project and separating the two wording variants. The second wording by itself permits one correct clean call with equal task weights. The wordings also change instruction position. In [20,000 resamples](results/resamples.csv) drawing whole problems within the four topics, 19,920 require at least one false alarm to get one target right with equal weights. The best clean count after changing weights is one in 13,660 resamples, two in 5,759, three in 580 and four in one. Each resample chooses its own cutoffs and weights. These are stability checks conditional on this training roster and the fitted predictors.
* [Convex combinations](results/hulls.csv) give separate impossibility results. For each block normalize the positive numerators on each side by the common denominator. The two sides have exactly equal weighted coordinate sums. No affine function can place the groups strictly on opposite sides. For the four output means, the two sides are three students and their three project-matched merges. For the six task-by-wording gaps, each class separately intersects the convex hull of controls. These claims concern perfect separation. They do not imply the one-of-seven bound for these richer features.

## Transfer to Opus

On [the same 48 problems](../delivery/design.py), the two coding requests and two output limits give 1,536 replies across four Opus releases. Each [point](results/opus.csv) uses 96 replies. For each release take the interval spanned by its two instruction means. Two different labels persist under both instructions only if the two intervals are disjoint. All four intervals [overlap at a common point](results/overlap.csv) at each limit. This persists when deleting any one problem. One fixed cutoff cannot assign two stable different labels. Separate prompt-specific thresholds and comparisons between paired scores answer different questions.

[Cross-instruction differences](results/contrasts.csv) subtract the standard mean of the second release from the code-first mean of the first. The nominal paired 95% intervals resample 48 problems within topic 200,000 times, adjusting both tails over 32 contrasts by Bonferroni. All 32 observed differences are negative. Four intervals include zero, all with 4.7 as the standard reference. The audit is retrospective, the replies came from one API batch and the model histories are unknown.

## When is a grading rule identifiable?

This separate mathematical check extends [the earlier four-rule comparison](../graders/). We added it after examining the empirical scores. The [pair counts](results/grade_types.csv) are observed OpenR1 grades. The [separation limits](results/identification.csv) are calculations for an assumed model, with no observed policy switches.

Orient each answer pair toward the answer favored by a binary AI grader. The program can fail both (F), pass both (P), prefer the other answer (O) or agree with the AI (A). Consider the four specified reward rules. Assume that the change in log odds of the AI-preferred answer equals a common unknown offset plus a common positive scale times the difference in reward, up to bounded error. The scale has a known lower bound b. With this offset, two types can never distinguish all four rules uniformly. F and P together with either O or A suffice for error strictly below b/4 in each coordinate. At b/4 even all four types allow a collision.

[Exact enumeration](graders.py) considers each nonempty subset and all six pairs of rules. In units of b set the smaller scale to one by homogeneity. The best relative offset centers the vector of differences, and splitting the residual error between the two rules halves the distance again. Minimize one quarter of the range over the other scale, trying one and each coordinate crossing above one. The range is linear between crossings, and nondecreasing on the last segment. The table includes a collision at the boundary. The calculations assume the same offset and scale across types. They cannot identify a training algorithm or the grader behind a proprietary system.

## Reproduction

From a clean checkout with Python 3.12 and NumPy 2.3.5, run the following. The optional export requires a new directory. The unit tests also use pytest.

```sh
python -m experiments.cutoffs
python -m experiments.cutoffs --export /tmp/openbench-cutoffs-new
python -m pytest -q tests/test_cutoffs.py
```

The analysis reuses [OpenBench numerical predictions](../paths/) and the [OpenR1 summary](../graders/results/rewards.csv). See [the source and license notes](../graders/). The public replay requires no private responses, model weights, provider accounts or GPU. The main repository check also verifies the source analyses.
