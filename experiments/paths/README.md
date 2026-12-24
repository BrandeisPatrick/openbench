# What model replies reveal about training

[Manuscript](https://github.com/BrandeisPatrick/manuscripts/blob/main/post-training/paper.pdf) · [Original timing plan](https://github.com/BrandeisPatrick/openbench/blob/0a6e633a718b5bde4b580cf2ea66da4a865dd96d/experiments/paths/protocol.md) · [Prediction plan](https://github.com/BrandeisPatrick/openbench/blob/aba3431b5847ec7c99d6703a0ca69112d480e2f8/experiments/paths/prediction.md) · [All numbers](results/)

**The text revealed the release much more readily than it revealed a transferable training method.** We have no verified Opus training labels. We tested the attribution rule on open models first. A rule that classifies ordinary starting checkpoints as products of a particular intervention cannot support a claim about a proprietary update.

## What a classifier can recognize

On the same 96 problems, with a two-fold split by problem, the original ridge predictor used the first 128 normalized characters of a single answer. Each fit saw 48 other problems, two replies per prompt and four labels, separately for each task and wording. The three Qwen3.5 sizes supplied the same four alternatives each. Two were parameter merges and two used multi-teacher distillation. The Opus labels were 4.7, 4.8, 5 and 5.5. Equal question counts do not equalize the scale of those changes.

| Label being predicted | Replies correct | One decision per checkpoint | Told one of each |
|---|---:|---:|---:|
| Opus version, same four versions | 3,265 / 4,608 (70.9%) | 4 / 4 | 4 / 4 |
| Qwen recipe, same checkpoints | 4,051 / 13,824 (29.3%) | 8 / 12 | 12 / 12 |
| Qwen recipe, unseen size | 3,601 / 13,824 (26.0%) | 3 / 12 | 8 / 12 |

[Classification results](results/classification.csv) use the mean score of the two other sizes in the last row. Using just one other size per fit gave 7,050 / 27,648 (25.5%) across directed pairs. These reuse test answers. Averaging across other recipes instead let a three-way size classifier label all 12 checkpoints by size. [TF–IDF logistic regression](results/alternatives.csv) on all returned text got 3/12 independent recipe decisions at an unseen size.

A [post hoc check](cohort.md) subtracted the mean score of each column across the four anonymous checkpoints and then picked each label independently. This gave 7/12 on the [held-out sizes](results/cohort.csv). The target set was balanced, although the predictions were unrestricted. Varying the number of questions from [one to 96](results/budget.csv) left the unadjusted rule near 3/12. Balanced assignment was sensitive to the questions. The correct complete ordering at 9B won 43.2% of problem resamples. The [central 95% ranges](results/precision.csv) hold fitted predictions fixed, so they omit variation from fitting and from new training runs.

On the [earlier 48 questions](../evidence/routing/protocol.md), a binary score distinguishing students from merges issued clear labels on [10 of 16 outside controls](results/choices.csv), including all three Qwen parents. [Increasing the bootstrap from 20,000 to one million draws](results/tails.csv) changed one marginal abstention on a student into a correct call. The false calls remained. This failed the criterion in [prediction.md](prediction.md). A positive sign for an Opus answer in that file is a diagnostic of this failed score. The hypotheses have no validated likelihoods or posterior probabilities.

With the [three known stages](stage_check.md) in Tülu 3 and Olmo 3 Instruct, both classifiers matched all six stages across projects when given one of each. [Average character length](results/length_order.csv) gave the same order in both halves. When tested on [two other task formats](results/assignment.csv), only one of eight complete assignments succeeded across the two directions and classifiers. Average [stage lengths](results/lengths.csv) on the new formats also changed order. These comparisons share models.

## Does a change of instruction hide a familiar release?

On [48 different coding problems](../delivery/), asking for Python code before the explanation reduced [frozen release accuracy](results/code_transfer.csv) from 309/384 (80.5%) to 108/384 (28.1%). The decrease was 52.3 percentage points [47.9, 56.3] at 512 tokens and 52.3 [47.9, 56.5] at 1,536, using paired percentile intervals adjusted across [four contrasts](results/accuracy_changes.csv). Identical totals mask [41 and 20 changed predictions](results/code_confusion.csv) between limits in the two instruction arms. The two budgets use separate calls.

[Refitting](results/refit.csv) on code-first examples from disjoint problems brought the opening ridge classifier to 58.3% and 56.0%. With the same split the lexical classifier reached 56.3% and 56.8% on the first 128 characters and 82.0% and 80.2% on the full visible text. These are release predictions. On Opus 5 the [unsupported Qwen recipe score](results/code_sensitivity.csv) switches sign at both limits under the same instruction change. No recipe labels are inferred.

The one-reply sign test for three sources cleared its threshold under the standard instruction and failed under code first, at both limits. Those 1,536 replies came from one batch. This is an exploratory check conditional on independence across problems. Failure to reject can result from weak discrimination. See the [single-draw plan](single_draw.md), [refit design](refit.md) and [width and mixture sensitivity](measurement.md).

## Tests of competing explanations

* [Timing](results/timing.csv) measures which of two adjacent changes is larger. All nine Qwen paths had the predicted sign, eight cleared zero on adjusted intervals and eight retained the sign on the other questions. The rule failed. [Choosing between the endpoints per request](results/routers.csv) reproduced both signs. The positions of the three checkpoints differ across recipes.
* [Equal training time](results/matches.csv) removes that spacing difference between two distillation branches. On the six suites at 16,384 tokens, using other-size references got 9/18 individual decisions and 9/9 forced pairs. [Overall accuracy alone](results/baselines.csv) also matched all nine pairs. Both [fixed replacements](results/paired.csv) could imitate the direction.
* [Pretraining](results/pretraining.csv) compares published task accuracy vectors. On all six Pythia trajectories of 2.8B and above, at both shot counts, the earlier change was larger even with the middle checkpoint only one third of the way through the primary window. [The same coarse measure on Qwen](results/task_means.csv) differs from our question-level and opening measures.
* [The four releases](results/releases.csv) were identifiable on other questions at 72.6% and 72.7% in opposite directions. Accuracy alone falls below the 75% ceiling for three shared sources. A [determinant sign](results/sources.csv) tests whether any three unchanged distributions of complete replies can account for all four services for each prompt. A [second implementation](results/single.csv) uses one answer per release at a time and classifiers fitted on the other panel. The [common threshold](results/thresholds.csv) gives lower bounds of about 11% on the mean probability of an exception to that routing rule in each direction. These calculations assume independent problems and exchangeable draws from a common source. Taking whole batches as observations gives zero lower bounds. Even [different instructions at one release](results/settings.csv) can change the result. The zero fallback bounds the positive part of the mean sign and therefore the nonnegative proportion of exceptions. No count of trained networks follows.

A second interpretation of the four-label test concerns the fraction of the 576 distinct user messages in each panel, with equal weight per message. Under independent draws, the expected sign at any message is an alternating multilinear function of its four reply distributions, conditional on the column replies or the external classifier. It vanishes if the distributions are linearly dependent. To see this, write one distribution as a linear combination of the others and expand. Each term has a duplicated row law and hence zero expectation by exchangeability. The sign is bounded above by one for all remaining messages. The `lower` column for [the two-reply sign at threshold 280](results/thresholds.csv) therefore also bounds the fraction of messages whose four distributions are linearly independent. The numerical bounds are 46.3% and 50.7%. This is a statement about distributions under the specified sampling model. It does not assign a label to any individual request.

## Reproduce offline

Use Python 3.12 and NumPy 2.3.5. From the repository root with the development dependencies available, run

```sh
python -m experiments.paths
python -m pytest -q tests/test_paths.py tests/test_prediction.py
```

The first command verifies all 37 output tables from 40 numerical input files and their upstream manifests. To write the outputs into a new, empty directory add `--export /path/to/fresh`. The full repository command `python -m experiments --check` includes this study. None of these runs invokes a provider or loads a checkpoint.

The public replay starts with within-prompt similarities, held-out scores, deterministic identifiers of study conditions, anonymous numeric response features and published grade records. It does not refit models from private replies. [Original and masked similarities](data.py) store the upper triangle at scale 10¹². The second block contains differences from the original. [Held-out scores](predictors.py) and [cross-fitted scores](crossfit.py) are in units of 10⁻⁸. [Alternate scores](alternate.py) and [transfer](stage_transfer.py) aggregate score sums by problem and label. Tied predictions share one hit, stored in twelfths where indicated. Label order is fixed in the corresponding source file. The initial and matched Opus studies use the same feature definition here, normalizing, stripping edges and then taking the first 128 characters once. The earlier variable-width code-opening analysis stripped again after truncation.

## Sources and optional re-extraction

The [original protocol](protocol.md) and [branch comparison](branches.md) preceded their respective calculations on previously analyzed data. [Alternative weights](stress.md), [bounds](limits.md), [turns](stages.md), [pretraining](pretraining.md), [supervised prediction](prediction.md), [matched folds](crossfit.md), [other classifiers](alternatives.md) [stage stress tests](stage_check.md) and [cohort diagnostics](cohort.md) are sequential exploratory additions. The file history records the order. The 9B multimodal project uses Qwen3.5-9B. Its key is `vl9` to distinguish it from the Li 9B group.

* OpenBench archives come from [routing](../evidence/routing/), [choice formats](../evidence/), [Qwen replication](../replication/), [initial Opus](../shift/), [matched Opus](../confirm/) and [one-draw code transfer](../delivery/). See those folders for prompts, acquisition instructions, settings, model pins and limits. Repeated panels reuse responses. Archived scores support checks conditional on the fitted rules. Generating fresh replies is a separate experiment and will change the hashes.
* [Xin Li et al., Beyond Teacher Assignment](https://github.com/LiXin97/DN-MOPD/tree/7a973203a765f6d54ec6e5457debd5015f90b667/reproduce) supply [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) per-question correctness data. We joined, reordered and anonymized those records and calculated same-position overlaps. No benchmark text is redistributed. The original [notice](https://github.com/LiXin97/DN-MOPD/blob/7a973203a765f6d54ec6e5457debd5015f90b667/reproduce/THIRD_PARTY.md) describes their sources.
* We extracted eight task rates from 480 files in [EleutherAI Pythia v1](https://github.com/EleutherAI/pythia/tree/a19eecb807ec2c79a39ebf18108816e6ffffc1d5/evals/pythia-v1), [Biderman et al.](https://arxiv.org/abs/2304.01373v2), under the [repository license](https://github.com/EleutherAI/pythia/blob/a19eecb807ec2c79a39ebf18108816e6ffffc1d5/LICENSE). The optional archive reader checks the ordered names and file hashes. We use published rates throughout.

To regenerate the numerical inputs with all original archives, start in a fresh directory as the destination. The optional lexical fits use scikit-learn 1.7.2, SciPy 1.16.3, NumPy 2.3.5, joblib 1.5.2 and threadpoolctl 3.6.0. Exact last digits in fitted predictions can depend on the numerical libraries. The remaining analyses use the included integer predictions.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d)
dn=/path/to/DN-MOPD
archive=/path/to/pythia-a19eecb807ec2c79a39ebf18108816e6ffffc1d5.tar.gz
python -m experiments.paths.extract runs "$out"
python -m experiments.paths.grades "$dn" "$out"
python -m experiments.paths.ancillary "$dn" runs "$out"
python -m experiments.paths.stages runs "$out"
python -m experiments.paths.pretraining "$archive" "$out"
python -m experiments.paths.fit runs "$out"
python -m experiments.paths.crossfit runs "$out"
python -m experiments.paths.alternate runs "$out"
python -m experiments.paths.stage_transfer runs "$out"
python -m experiments.paths.lengths runs "$out"
python -m experiments.paths.single_draw runs "$out"
python -m experiments.paths.refit runs "$out"
python -m experiments.paths --inputs "$out"
```

Use DN-MOPD at `7a973203a765f6d54ec6e5457debd5015f90b667` with its original Git history and the [Pythia source archive](https://github.com/EleutherAI/pythia/archive/a19eecb807ec2c79a39ebf18108816e6ffffc1d5.tar.gz). No text responses, generated code, account identifiers or credentials are required for the default replay.
