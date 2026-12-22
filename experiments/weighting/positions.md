# Do matching draw positions inflate agreement?

This check followed the primary and paired analyses. It is exploratory and leaves all decisions unchanged. The authors use a [common evaluation seed](https://github.com/LiXin97/DN-MOPD/blob/7a973203a765f6d54ec6e5457debd5015f90b667/eval/README.md). Their per-question records preserve correctness in sampling order. If runs share random numbers, the same sample position may agree more strongly across runs. Order can also be informative for other reasons. Different sample positions do not guarantee independent draws.

## Calculation

For one suite with K draws, let x and y denote the changes in correctness for a reference and target at each question and draw position, scaled to percentage points. Center each column across questions. Let C be the mean product of the question-level row averages. Let J be the mean product at corresponding positions, averaged over questions and positions. C averages all K squared pairings, of which K match positions. Removing those K terms changes C to

```text
C_other = (K C − J) / (K − 1)
```

We average the restricted covariances across the six suites and divide by the original within-suite reference standard deviation. We recompute the column means and the original reference scale in every paired bootstrap draw. This holds the score units fixed. Suites have 64, 6 or 16 samples per question. Each uses every ordered pair of distinct positions.

[All estimates](results/positions.csv) use the original analysis population. The estimate column uses different positions, and drop is the original slope minus the restricted slope. All new intervals are ordinary paired 95% intervals conditional on the published evaluations. The per-size R-squared column gives 100 times squared weighted correlation of the original centered changes. We do not pool these fractions. A positive association need not explain most variation.

## Findings at the 16,384-token cap

The same-size DN versus Label slope decreased by 0.91 [0.61, 1.22] to 1.81 [0.84, 2.73]. Using the other sizes gave 0.15 [−0.45, 0.77]. The paired difference was 1.67 [0.59, 2.70]. The original reference explained 10.8%, 7.5% and 0.9% of observed within-suite variation at 2B, 4B and 9B. The constant weights (2, 1, 0.25) also gave a restricted slope of 1.81 against Label. DN minus that rule was 0.003 [−0.69, 0.71]. The interval leaves differences possible.

At 2B and 4B, the paired difference between lowering instruction feedback and raising mathematics feedback changed from 2.47 to 1.44 [0.23, 2.62]. The reference is the DN versus Label change. These projections measure association with that change and do not rank the methods by accuracy.

## Inputs

The [per-position table](results/position_differences.csv.gz) stores paired changes in the binary grade at each sample position, −1, 0 or +1. We verify that all sum to the earlier [per-question differences](results/differences.csv.gz). No individual model replies, benchmark texts or separate arrays of grades per model are included. These files derive from the DN-MOPD authors' public records under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [attribution and reproduction](README.md).
