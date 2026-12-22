# Do the same questions improve across training seeds?

[Source paper](https://arxiv.org/html/2609.35347v1) · [Public records](https://github.com/LiXin97/DN-MOPD/tree/7a973203a765f6d54ec6e5457debd5015f90b667/reproduce) · [Analysis plan](https://github.com/BrandeisPatrick/openbench/blob/b11e7a9b00301ff950cf4fac82a8198faeceabf4/experiments/weighting/protocol.md) · [All projections](results/projections.csv) · [Paired follow-up](results/sensitivity.csv)

We reanalyzed the evaluation records of Li et al. This study made **no new inference requests**. It is separate from the [OpenBench replication](../replication/), which asks the models to solve, program and rewrite the same problems.

## Main result

The same questions tended to improve when the reference came from other training seeds at the same size. This association weakened when the reference came from other sizes. It did not distinguish adaptive weighting from both fixed alternatives.

Both students learn from the same three specialists. Label gives each domain weight one. DN recomputes the weights from feedback in each training batch. The main target uses training seed 42. The reference averages the change from Label to DN over seeds 43 and 44 on each question. Match the model size or average the other two sizes. Subtract each suite mean on both sides. A positive projection means larger gains on the questions where the reference also gained more, beyond that suite's average.

| Reference | DN minus | Projection | Adjusted interval | Meets rule |
|---|---|---:|---:|---|
| Same size | Label | +2.73 | [1.49, 3.95] | Yes |
| Same size | Fixed 2, 1, 0.25 | −0.14 | [−0.98, 0.72] | No |
| Same size | Frozen initial weights | +0.87 | [−0.03, 1.75] | No |
| Other sizes | Label | +0.07 | [−0.73, 0.90] | No |
| Other sizes | Fixed 2, 1, 0.25 | −0.08 | [−0.77, 0.60] | No |
| Other sizes | Frozen initial weights | −0.44 | [−1.13, 0.25] | No |

Each projection is the change in target accuracy in percentage points per standard deviation of the reference change. A projection is a slope. It can be positive even when overall accuracy falls. We give equal weight to the six suites and then to three sizes, 2B, 4B and 9B. The main evaluation cap is 16,384 tokens. The adjusted intervals use 20,000 question resamples and account for six comparisons. They describe variation across questions conditional on the available models. At the same size the DN versus Label estimate was +2.72 with seed 43 held out and +2.58 with seed 44 held out. The same-seed Label rerun versus Label scored +0.25 [−0.49, 1.00] using an ordinary 95% interval.

## Checks after seeing these results

The [paired analysis](sensitivity.md) compares the same target with both reference sets. The projection fell by 2.66 points [1.62, 3.62] on changing size. At 2B and 4B the authors also varied the two main weights individually. Relative to Label, reducing only instruction feedback to 0.25 gave +3.57 and doubling only mathematics gave +1.10. The paired difference was +2.47 [1.33, 3.57]. The numbers in this paragraph use ordinary paired 95% intervals. The [table](results/sensitivity.csv) includes wider intervals for the twelve follow-up estimates at both caps. The choice of comparisons was exploratory.

Only one project supplies this calibration. The student runs share a pool of teachers at each size. Evaluation uses the same questions and common generation settings. Difficulty, truncation and generic changes in competence can affect alignment. Failure to distinguish two rules leaves open differences in behavior.

## Sample position

All runs used a common evaluation seed. [Excluding products at matching sample positions](positions.md) reduced the same-size estimate from +2.73 to +1.81 [0.84, 2.73] and gave +0.15 [−0.45, 0.77] for the other sizes. The constant rule also gave +1.81 against Label. This post hoc check cannot establish that the remaining draws are independent.

## What would 150 questions show?

In a [retrospective subsampling check](subsamples.md), each of 5,000 selections used 25 questions per suite and four draws per target model. The reference used the remaining draw positions from other training runs. We paired each selection with a second analysis using the same draw assignments on all 1,243 questions. For each comparison below we averaged the projections over the three target sizes and used a reference at the same size.

| Positive projection | 150 questions | 1,243 questions |
|---|---:|---:|
| DN minus Label | 82.84% | 99.20% |
| Fixed weights (2, 1, 0.25) minus Label | 82.22% | 99.32% |
| DN minus fixed weights (2, 1, 0.25) | 50.22% | 49.70% |
| DN above all three alternatives | 38.02% | 45.90% |

More questions stabilized the ordering against Label for both weighting rules. The direct comparison stayed close to an even split. These [fractions](results/subsamples.csv) count positive signs in overlapping samples of the same evaluations. They give no guarantee of power on a new model.

## Reproduce locally

From the OpenBench root, run the following commands. No model weights or access tokens are required.

```sh
uv sync
uv run python -m experiments.weighting
uv run python -m experiments.weighting.sensitivity
uv run python -m experiments.weighting.positions
uv run python -m experiments.weighting.subsamples
```

To derive all paired counts from the original authors' numerical files, use a fresh checkout with their pinned revision and a separate output directory.

```sh
git clone --no-checkout https://github.com/LiXin97/DN-MOPD.git ../DN-MOPD
git -C ../DN-MOPD checkout --detach 7a973203a765f6d54ec6e5457debd5015f90b667
uv run python -m experiments.weighting --source ../DN-MOPD --root runs/weighting --write
uv run python -m experiments.weighting.sensitivity --root runs/weighting --write
uv run python -m experiments.weighting.positions --source ../DN-MOPD --root runs/weighting --write
uv run python -m experiments.weighting.subsamples --root runs/weighting --write
```

The importer checks the question identity, draws and mean correctness of all 960 model, benchmark and cap combinations. The projection uses 31 of 80 checkpoints on all 1,243 questions at both caps. In [differences.csv.gz](results/differences.csv.gz), rows are sorted by question ID and input hash within suite, size and cap. Each column is an integer difference in correct answer counts from the corresponding seed's Label checkpoint. A blank indicates a single-component control unavailable at 9B. The score code divides by the original sample count and multiplies by 100. The [provenance record](results/provenance.json) gives the exact model mapping, hashes, question count and source revision.

## Attribution

The records underlying this analysis are by Xin Li, Hao Jiang, Xin Gao, Annan Wang, Yuchen Xie, Jinghao Guo, Xingwei Qu, Yichi Zhang and Chau Yuen, [Beyond Teacher Assignment](https://arxiv.org/abs/2609.35347v1) (2026). Copyright 2026 The DN-MOPD Authors. Their [evaluation records](https://github.com/LiXin97/DN-MOPD/blob/7a973203a765f6d54ec6e5457debd5015f90b667/reproduce/LICENSE) are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The derived numerical data in this folder retain that license. We selected and paired checkpoints, removed problem identifiers and computed new comparisons from paired grade differences by question and sample position. No benchmark question text or generated answers are included.
