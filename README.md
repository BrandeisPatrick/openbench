# OpenBench

**Can a change in behavior reveal a change in post-training?** We test predictors on releases with documented training. A score jump could reflect a different starting model, an inference change, a change in how teachers contributed to training, or several of these at once.

[Read the paper](https://github.com/BrandeisPatrick/manuscripts/blob/main/post-training/paper.pdf) · [Probe and proof](experiments/probe/) · [Reward tests](experiments/penalty/) · [Training domains](experiments/objectives/) · [Opus comparisons](experiments/censoring/) · [Manuscripts](https://github.com/BrandeisPatrick/manuscripts) · [Offline checks](#reproduce-the-results)

## Can we recover AI involvement in the training reward?

Our [controlled study](experiments/factorial/) fixes the Qwen2.5-1.5B-Instruct parent and candidate answers. It crosses three reward rules with weighted supervised fine-tuning and direct preference optimization, with two training seeds per cell. The primary prediction is program-only versus AI-assisted grading. We also ask whether that prediction transfers between learning procedures and how often answer selection alone triggers the same claim. See the [study protocol](experiments/factorial/protocol.md).

## Can a probe tell when an AI grade changes a reward?

On a fixed question, we test whether a second grader tends to rescue failed answers or reward successful ones. A [probe using two grades](experiments/probe/) can distinguish these effects under explicit assumptions. In controlled simulations on 191 archived pools we changed only which answer a service returns. With a known pool and two candidates, a test uniquely identified Rescue in 973 of 1,024 trials and equal addition in 975. When an unmodeled third candidate entered the additive selector, 891 of 1,024 trials were incorrectly called Rescue. Allowing for the extra candidate cut those calls to 11 and left 952 ambiguous. A [question-specific likelihood](experiments/probe/#keep-each-questions-prediction-separate) can recover more Rescue cases. Its success depends on which selector is present and what the auditor knows. This is evidence about selection. No verified training intervention or Opus history was recovered by this probe.

[Proof and example](experiments/probe/#what-is-identifiable) · [Question index](experiments/probe/addresses.csv) · [Simulation results](experiments/probe/results/magnitude.csv) · [Likelihood bound](experiments/probe/results/likelihood.csv) · [Opus feasibility](experiments/probe/results/opus.csv)

## Can we recover the method on open models and apply it to Opus?

On [20 checkpoints from other training projects](experiments/cutoffs/), a score fitted to distinguish weight merging from multi-teacher distillation could identify even one of seven targets only at the cost of at least four false alarms on 13 controls. We tested all 231 pairs of cut positions. Allowing arbitrary nonnegative weights on solving, coding and rewriting gave at most one correct label without errors. If the weights can be negative, the [exact maximum rises to two](experiments/cutoffs/results/task_hulls.csv). These are limits for the archived scores.

The [Opus test](experiments/cutoffs/results/overlap.csv) asks whether a fixed cutoff can assign different method labels that persist when we ask for code first. None can on these four releases at either output limit. Opus training histories remain unknown. A [separate mathematical result](experiments/cutoffs/results/identification.csv) identifies conditions under which three comparisons can distinguish four grading rules. No model has been assigned a grader on this basis.

[Open-model proof](experiments/cutoffs/results/dominance.csv) · [False alarms by number of correct calls](experiments/cutoffs/results/frontier.csv) · [Code and checks](experiments/cutoffs/)

## Does a second grader leave a trace?

On two sets of 96 problems, we compared Opus answers that an external math program accepted. Among pairs where exactly one release used a LaTeX box, Opus 4.8 used it in 30 of 33 cases on the first set and 26 of 31 on the second. Opus 5 used it in the remaining cases. Under independent sampling, that pattern challenges a fixed generator that gives every accepted answer the same relative weight while rescoring failures. This exploratory marker was chosen after inspecting summaries. A test counting whole batches is inconclusive. A separate replay changed 832 of 3,840 potential referrals by putting the answer key in a box without changing any reply. We cannot infer the grader used for training from these counts.

In [294,551 pairs of DeepSeek R1 answers](experiments/graders/results/pairs.csv), a program and an AI evaluator picked opposite winners less than 1% of the time. The AI alone chose a winner on 33.7%. Those ties suggest a way to test when a second grade can affect a decision. The new Qwen policy comparison is planned.

[Study and reproduction](experiments/graders/) · [Conditional comparisons](experiments/graders/results/invariance.csv) · [Answer key sensitivity](experiments/graders/results/contrasts.csv) · [Proposed checkpoint test](experiments/graders/protocol.md)

## Can a classifier recover the training recipe?

In a [four-way comparison](experiments/paths/crossfit.md), the Qwen3.5 recipe labels reached 29.3% per reply on the training checkpoints and 26.0% at a new size, against a 25% chance reference. A second classifier reached a similar result. Given one of each recipe, the first classifier matched all 12 familiar checkpoints. Without that constraint it got eight right. At a new size, [increasing from one to 96 questions](experiments/paths/results/budget.csv) left individual decisions around 3/12. Comparing each checkpoint with the unlabeled group gave 7/12 on 96 questions.

[Known training stages](experiments/paths/results/assignment.csv) also looked easier with a complete roster. Both classifiers ordered Tülu and Olmo correctly in both directions, but sorting by mean reply length worked too. Only one of eight assignments succeeded after switching tasks. A separate test rejects a [specific routing explanation](experiments/paths/limits.md) for four Opus labels under explicit sampling assumptions. The result does not identify the training method.

[Study and offline replay](experiments/paths/) · [Prediction results](experiments/paths/results/classification.csv) · [Cross-project controls](experiments/paths/results/choices.csv) · [Routing bounds](experiments/paths/results/thresholds.csv)

## Earlier comparison of changes in Opus and open models

**We have not recovered an Opus training recipe.** The same comparison on [known Qwen changes](experiments/alignment/results/identification.csv) picks the correct label in five of nine cases when forced to choose. Requiring a positive score and a clear advantage over both alternatives produces one wrong label and eight abstentions. The rule abstains on all five Opus updates.

On [96 shared problems](experiments/alignment/), we compared five adjacent Opus updates with three documented changes to Qwen3.5. With topic-stratified resampling, one of 15 signed comparisons had an adjusted interval entirely above zero. Opus 5 to 5.5 resembled a move from parent to distilled student. Both started fewer coding replies with heading-style prefixes. After deleting only the initial heading markers and following whitespace across all tasks, the score fell from +0.069 to −0.003. The check was exploratory. The result is sensitive to formatting and cannot identify the training method.

[All 15 comparisons and checks](experiments/alignment/results/intervals.csv) · [Heading counts](experiments/alignment/results/rates.csv) · [Offline reproduction](experiments/alignment/#reproduce)

## What can an output change rule out?

* **Objective.** In [a published set of specialist models](https://arxiv.org/abs/2511.11500v3), abstention orders all ten math comparisons by the penalty for an error. A [reanalysis](experiments/penalty/) finds that a single fixed population of possible answers can reproduce the three-way rates and even the published counts of frequently skipped questions. Separating format errors from ordinary errors rules out a perfect match. Only 13 of 40,608 math slots need an exception.
* **Strategy.** In [a second study](https://arxiv.org/abs/2601.20126v1), all 15 comparisons within one training procedure show rising abstention with reward. Even so, the correct and incorrect rates [require exceptions on 8% of the population](experiments/penalty/results/replication.csv) at face value. The rates come from small samples. The calculation diagnoses the reported tables.
* **Frontier releases.** On [96 matched problems](experiments/censoring/), even arbitrary right truncation leaves a 21.9–24.2 point distance between Opus 4.8 and 5 in where a function definition first appears. On 48 other problems, requesting code first puts both releases at the same ceiling. These observations cannot identify the underlying training procedure.

The [training-domain tests](experiments/objectives/) use open checkpoints with known training. Gain profiles identify the teacher's specialty in eight of nine single-teacher students across model sizes. They also flag mixed models, prompts and inference changes. All new analyses use existing measurements. Run `uv run python -m experiments --check` to verify the complete public record offline.

## Earlier calibration of teacher weighting

### Distinguishing a new training rule from a change of model size

We compared Qwen3.5 models trained with two ways of weighting the same teachers. In each test we learned the signature on one size and used it to diagnose the other two. The cases below are 36 constructed comparisons of 18 checkpoints. Each uses accuracy and mean response length at the same output limit of 16,384 tokens.

| What the observer subtracts from the change | Correctly finds no switch / 18 | Correct switch direction / 18 |
|---|---:|---:|
| Nothing | 0 | 9 |
| Difference between starting models | 12 | 14 |
| Difference between two related students trained with a common recipe | 18 | 18 |
| Difference between two related students, one trained with unit weights and one with adaptive weights | 1 | 9 |

The common recipe added teacher imitation early in training. Subtracting a balanced panel mean also worked when the observer could access all twelve comparisons per pair of sizes. In a separate test, two nonadaptive weighting rules reproduced the signal. On other projects the method did poorly distinguishing mixed reinforcement learning from distillation. Treat the result as a controlled example of identifying a shift in emphasis. The data do not reveal how a private model was trained.

The [weighting analysis](experiments/identify/) combines earlier OpenBench measurements with a reanalysis of [Li et al.](https://arxiv.org/abs/2609.35347v1). It acquired no new responses. Run `uv run python -m experiments.identify` for this study alone.

### A second training project

On the published means of [Sun et al.](https://arxiv.org/abs/2609.23697v4), a reference trained on another prompt mixture raised the primary score from 2/8 to 6/8. Using the Qwen3.5 direction with that reference gave 8/8 and 23/24 across the three comparisons. Math accuracy alone made identical decisions. The same score mistook a rule selecting one teacher by prompt label for adaptive weighting. See [the external study and its limitations](experiments/identify/#external-study-with-different-students-teachers-and-prompts).

### A check for model developers

If the same intervention has very different effects on two starting models, even a known baseline may fail to separate a change in training from a change in the model. The [calibration check](experiments/identify/#can-any-correction-work) takes three measured effects and reports whether a common correction can work on the observed scores. It requires labeled control runs.

## Separate study of code extraction

**Which code block counts?** Selecting the first complete Python or unlabeled block favored Opus 4.8 over 5. Selecting the last favored Opus 5 on the same sets of replies. This pooled reversal depends on which blocks and prompts qualify. The [alternate-position check](experiments/confirm/stress.md) measured a **61.72 percentage point change** between those two comparisons.

[Working paper](https://github.com/BrandeisPatrick/manuscripts/blob/main/openbench/paper.pdf) · [Block selection](experiments/confirm/#when-does-block-choice-matter) · [Checked outcomes](experiments/confirm/results/stress_decision.json) · [Reproduce offline](#reproduce-the-results)

| Same 384 replies per release | Opus 4.8 | Opus 5 | 4.8 minus 5, percentage points |
|---|---:|---:|---:|
| Function in first eligible block | 352 | 160 | 50.00 [42.97, 57.03] |
| Function in last eligible block | 98 | 143 | −11.72 [−21.61, −1.82] |
| At least two eligible blocks | 256 | 21 | |

Each rule picks a complete Python-labeled or unlabeled block, then applies the same static syntax check. Empty, refused and capped replies still count. We used the opposite instruction positions on the same 96 matched problems. The [plan](https://github.com/BrandeisPatrick/openbench/blob/34190dce320cde8171fb9feaed706b1c1bf3941b/experiments/confirm/stress.md) specified the comparisons before we scored first and last on these replies. Other indicators were already known. The [98.33% intervals](experiments/confirm/results/stress_intervals.csv) cover three tests including the difference of the two gaps [54.43, 69.01]. This is an exploratory check within one study. It measures what a parser can extract. Code quality and the underlying training recipe remain unresolved.

**The limit on that claim matters.** One of the two instructions showed a reversal on its own. Among 275 replies on which the two selectors disagreed, 163 rejected blocks failed to parse as Python. All 163 were unlabeled. [Requiring explicit Python labels](experiments/confirm/scope.md) put 4.8 ahead on both rules, by 50.00 points for first and 15.36 for last. The measured advantage still shifted by 34.64 points.

## The matched replication

**Which model update stands out depends on what you measure.** On 96 new problems, the larger shift in the first 128 characters came from Opus 4.7 to 4.8. The larger loss of extractable Python functions came from 4.8 to 5. Both parts of the [matched test](experiments/confirm/) passed. We measured averages over these prompts at a 512-token cap.

[Working paper](https://github.com/BrandeisPatrick/manuscripts/blob/main/openbench/paper.pdf) · [Frozen replication protocol](https://github.com/BrandeisPatrick/openbench/blob/efc9a0ad03b617b3e8731450a52dff72bebf3fe3/experiments/confirm/protocol.md) · [New problems](experiments/confirm/situations.tsv) · [Results](experiments/confirm/results/) · [Reproduce offline](#reproduce-the-results)

| Matched replication | 4.7 → 4.8 | 4.8 → 5 | 5 → 5.5 |
|---|---:|---:|---:|
| Change in coding openings (MMD² × 50) | 46.73 | 24.54 | 26.56 |
| Loss of extractable functions (percentage points) | 2.60 | 15.10 | 23.70 |
| Loss under a strict code-block rule (percentage points) | 6.25 | 46.35 | 9.64 |

The first two updates differ by **22.19** distance units in one direction and **12.50** percentage points in the other. The adjusted 98.75% intervals are [16.58, 27.67] and [4.95, 20.05]. The last update had a larger observed function loss than either, so the planned comparison does not locate a unique maximum. Requiring a complete, parseable block widened the 4.8-to-5 gap by 31.25 points on the same replies.

We obtained 15,168 API results across three studies, including 6,144 in this replication. We kept refusals and truncated responses. The estimated [Batch cost](https://platform.claude.com/docs/en/about-claude/pricing) was $51.85. The public release contains problem texts, code, numeric indicators, case scores and intervals. Raw replies stay private. We never executed the generated code. These measures cannot identify program correctness or a private training method.

## How the comparison arose

**Did Claude Opus change more at the move from 4.8 to 5?** We tested six releases on the same 96 situations. We asked each model to solve each problem, write a reusable function and rewrite it without solving it. The largest observed shift in how replies start was one release earlier, from 4.7 to 4.8.

[Read the working paper](https://github.com/BrandeisPatrick/manuscripts/blob/main/openbench/paper.pdf) · [Study and data](experiments/shift/) · [Problems](experiments/replication/situations.tsv) · [Frozen test](https://github.com/BrandeisPatrick/openbench/blob/6d4883b469c963e2faba8467cdf6ed081b20da55/experiments/shift/protocol.md) · [Reproduce offline](#reproduce-the-results)

| Update | Change that recurs across task specifications | 95% interval |
|---|---:|---:|
| 4.5 → 4.6 | 4.48 | 3.72 to 5.26 |
| 4.6 → 4.7 | 5.25 | 4.36 to 6.17 |
| 4.7 → 4.8 | 9.53 | 8.29 to 10.80 |
| **4.8 → 5** | **3.36** | **2.82 to 3.93** |
| 5 → 5.5 | 3.64 | 3.08 to 4.22 |

The preselected update scored **3.23 points below** the average of its neighbors (paired 95% interval −4.04 to −2.37). These are similarity units for visible text. The first update also changes the thinking mode. The task-specific score detected a known checkpoint switch on open models. It also responded to changing the strength of a weight merge. A change in this score cannot identify how a private model was trained.

The same 512-token cap had different consequences for code. We could extract a Python function with an argument and a return expression in 378 of 384 replies for 4.8 and 317 for 5. [This exploratory check](experiments/delivery/) examines structure, without executing code or measuring correctness.

**The gap did not meet our replication rule.** On 48 other problems, the 512-token extraction counts were 96/96 and 93/96. Both models reached 96/96 when asked for code first or given more tokens. This leaves too few misses to infer that either intervention reliably closed the primary gap. Requiring an intact code block made the difference larger, with 93 versus 75 successes in the original follow-up condition. See the [controlled comparison](experiments/delivery/), [protocol](experiments/delivery/protocol.md) and [decision](experiments/delivery/results/heldout_status.json). The [new matched replication](experiments/confirm/) restores the original requests on fresh problems. It leaves this failed transfer test unchanged.

## Earlier tests of training attribution

We compared multi-teacher on-policy distillation (MOPD), mixed reinforcement learning (RL) and weight merging where matched checkpoints were available. The test with known specialists [passed in four of eight student comparisons and flagged one of seven controls](experiments/evidence/routing/results/decision.json). The objective required eight passes and no false alarms. The [new open replication](experiments/replication/) tests two merges. It lacks a matched mixed-RL checkpoint.

### A change in the merge reverses the rewrite ranking

We [predicted](https://github.com/BrandeisPatrick/openbench/blob/877d38de9b020a0a6ae1588cc7959816aeece9a9/experiments/replication/protocol.md) that a distilled student would score higher on relative instruction-teacher similarity than two merges when asked to rewrite a problem. Across 96 new situations the student scored 1.40 points above the mean of the three specialists and 1.12 points below the model that added their full weight changes to the parent. This order held at 2B, 4B and 9B. The same teachers produced both merges. The [replication](experiments/replication/) collected 172,800 openings from 30 configurations.

The student scored 1.89 points above its parent, yet changing how much weight each teacher received during distillation gave an inconclusive −0.12-point difference. A score built from other projects without using teacher responses [missed all six student comparisons](experiments/replication/#correction-to-the-supplemental-transfer-intervals). [Changing the score](experiments/shift/results/reference_sensitivity.csv) reverses the comparison with the stronger merge. The relative rewrite measure rewards dissimilarity to the other teachers as well as similarity to the instruction teacher.

## Do the same questions improve across training seeds?

We [reanalyzed public evaluations](experiments/weighting/) from a study that changed the weights of the same three specialist teachers. After removing each benchmark's average gain, the change on individual questions repeated across training seeds at a given size. The projection was +2.73 percentage points per standard deviation of the reference change and fell to +0.07 with references from other sizes. A fixed weighting reproduced a similar pattern. These data come from [Li et al.](https://arxiv.org/abs/2609.35347v1) and add no new inference requests.

## Evidence, advice and written calculations

We change which number follows from the facts, whether the facts suffice, and which answer someone suggests. The first test learns a score on two Qwen3 4B checkpoints and applies it to previously unseen kinds of problems. Its primary test uses the 8B pair. The decision rule, parser and question bank were [fixed before inference](https://github.com/BrandeisPatrick/openbench/blob/192a30bd0a714266606ae7c74d8c0529c06289c9/experiments/evidence/protocol.md). The [weights](https://github.com/BrandeisPatrick/openbench/blob/d6771b49314e0213276dfbb61376c54134e3e0f4/experiments/evidence/results/direction.json) were published before inspecting test scores.

The score missed all ten student comparisons and flagged one of twelve controls. The control was the preference update in Olmo 3. The [signed gaps](experiments/evidence/results/profile.csv) compare each student with mixed RL, its parent and a merge wherever available.

| Student minus mixed RL | Score gap | 95% interval | Invalid student replies | Invalid mixed-RL replies |
|---|---:|---:|---:|---:|
| Qwen3 4B | +2.26 | [−0.15, +4.63] | 0.0% | 2.2% |
| Qwen3 8B (primary) | −14.57 | [−18.85, −5.94] | 59.0% | 93.5% |
| Qwen3.5 9B | −1.36 | [−2.84, +0.16] | 0.0% | 0.0% |

The intervals resample 24 whole test templates within subject. They exclude variation across new training runs. Invalid replies remain in the score. At 9B the [answer distributions differ](experiments/evidence/results/rotation.csv) even after averaging over answer order. The score still fails to identify the student. No reweighting of the three observed measures gives one threshold separating all ten student gaps from all twelve control gaps. The [exact arithmetic](experiments/evidence/results/geometry.json) establishes this for the measured gaps only. Asking the [teachers](experiments/evidence/results/teacher_comparisons.csv) helped distinguish the 9B student from its parent. It did not distinguish it from mixed RL.

## Checks on the response format

A separate [calculation experiment](experiments/evidence/drafts/) crosses the checkpoint that writes a solution with the checkpoint that reads it. Each reader sees the same set of drafts as its comparison model. Some drafts were written for a different record of the same problem. The [follow-up plan](https://github.com/BrandeisPatrick/openbench/blob/9d5c846ddb7a12b8b45d0ec4e01d0eb62d3306b2/experiments/evidence/drafts/protocol.md) followed inspection of the 4B and Tülu results. It leaves the original decisions unchanged. When the 4B student read a matching calculation, tracking averaged +97.7 points. A calculation for the other input brought it to −79.2. The [predicted influence difference](experiments/evidence/drafts/results/screen.csv) passed on none of the three student pairs.

The [one-token check](experiments/evidence/choices/) repeats the same prompts, calculations, model and seeds for eight configurations, permitting just A, B or C. The [plan](https://github.com/BrandeisPatrick/openbench/blob/a2e2f7916b74c1ad4d5980d0be6a1b9581eeb4e8/experiments/evidence/choices/protocol.md) followed the large invalid rate at 8B. On the same 96 problems, the 8B gap changed from −15.13 to −4.66 points. The [post hoc decomposition](experiments/evidence/choices/results/roles.csv) also shows that the student's advantage on its own calculations fell from 15.10 to 0.43 points. A required choice changes the response distribution, so this diagnostic cannot recover a hidden answer.

## What do the models repeat?

A [post hoc analysis](experiments/evidence/repeats.md) uses two independent draws per prompt. On complete short questions the final RL step increased Tülu 3 agreement by 7.55 percentage points. Repeating the same wrong choice accounted for 6.09 points. Olmo 3 agreement rose by 3.07 points despite a 0.48-point fall in repeated wrong choices. Preference training also increased agreement in both models.

## Natural openings on three tasks

We [specified a separate study](https://github.com/BrandeisPatrick/openbench/blob/2ce3740b36185671602daa8a1bc0632ffe627c2a/experiments/evidence/routing/protocol.md) on 72 new situations. The model first sees the same facts in three kinds of prompt. We ask for a calculation, a reusable program or an edited problem. We compare its response opening with the specialist for the requested task and then repeat the analysis using only an earlier pair of models.

The [8B student exceeded mixed RL](experiments/evidence/routing/) by 3.16 points in relative agreement with the assigned teacher (95% interval +1.53 to +4.89). At 4B this difference was −1.00. One of seven controls passed the teacher test. Without teacher access the 8B contrast passed, as did six of twelve controls.

The clearest pattern appeared on rewriting, a task selected after seeing the breakdown. Each of three students ranked above all its alternatives, producing eight positive gaps. These results depended on the reference models. For the 8B student against mixed RL, the [rewrite gap](experiments/evidence/routing/reference.md) fell from +6.97 with its own teachers to +0.14 with the project's 4B specialists and −0.68 with another project's specialists. Under the original references, three merges outranked their parents on average and two did so under both wordings. This observation motivated the [replication](experiments/replication/).

## Explicit length requests

We [fixed a separate test](https://github.com/BrandeisPatrick/openbench/blob/2b9eb1a4a928bf8e29a4587ba522517233f95686/experiments/evidence/budgets/protocol.md) on six checkpoints. Each problem contains the number 512 or 1,536 as a length request or as an identifier. The actual generation cap stays at 2,560. We count the entire continuation.

[L1-Exact](experiments/evidence/budgets/) gained 72.9 points over its parent at 1.5B and 75.0 at 7B with the published request. With a paraphrase, the gains were −3.1 and 43.2. The ordinary math RL control passed on neither wording. The original test passed at 1.5B, but the prespecified transfer requirement across wordings and sizes failed.

## Reproduce the results

From the repository root with Python 3.12, verify all public numerical analyses offline. This includes the new recipe comparisons, the three Opus studies, code extraction statistics, the earlier reporting and question-order studies, the six calibration panels and the separate [reanalysis of published grades](experiments/weighting/).

```sh
uv sync
uv run python -m experiments --check
```

To check the classifiers and checkpoint comparisons alone, run `uv run python -m experiments.paths`. To check only the earlier matched study from the published numeric inputs, run `uv run python -m experiments.confirm.analysis`, `uv run python -m experiments.confirm.boundary`, `uv run python -m experiments.confirm.diagnostics` and `uv run python -m experiments.confirm.components`. To check the reader comparisons, run `uv run python -m experiments.confirm.readers`, `uv run python -m experiments.confirm.selection` and `uv run python -m experiments.confirm.stress`. Run `uv run python -m experiments.confirm.scope` to check the label and wording analyses. All checks run locally without model weights or API calls.

### Run all calibration checkpoints

Use the [inference environment](experiments/evidence/README.md) with an 80 GB GPU and space for the combined weight cache. The two panel guides separately allow 550 GB and 420 GB of working space. For a single combined run, allow roughly 1 TB. The following command starts or resumes all six calibration panels in sequence.

```sh
python -m experiments --run
```

With no flag, the command previews the plan without inference. Use `--verify` to check existing private records. Pass `--out /path/to/runs` to select a different parent directory for the six run folders. This entry point does not rent hardware, upload results or overwrite the public summaries. For only the [new replication](experiments/replication/), use `python -m experiments.replication --run`. The earlier pilot and reporting studies have separate acquisition commands below.

## Earlier reporting studies

### Transfer to new problems and checkpoints

The [frozen test](https://github.com/BrandeisPatrick/openbench/blob/83a5d5f53ec0c6b7f9e49595370ea8549f7e1731/experiments/transfer/protocol.md) asks whether requiring a report lowers numerical accuracy more for multi-teacher on-policy distillation than for mixed RL. It uses 150 new science problems, two wordings, two scoring deadlines and six draws per prompt. The mean differences were −3.0 percentage points at 4B, +20.3 at 8B and +3.1 at 9B. Only 8B met the criteria. One of five controls also passed. At 9B, the starting checkpoint showed a larger gap (+5.7 points) than the distilled checkpoint. The measure failed the transfer test.

A separate [instruction-order check](https://github.com/BrandeisPatrick/openbench/blob/24e12dcf0ade724e3361729930f1a089a1527988/experiments/transfer/placement.md) was specified after inspecting the new 4B pair. It keeps the words fixed and moves the two sentences that specify the result line. For the 4B mixed-RL checkpoint, correct final labels rose from 22 to 833 out of 900 while correct labels anywhere rose from 819 to 833. At 8B, correct labels anywhere fell from 597 to 71 for mixed RL. At 9B, the two scores rose together for both checkpoints. This follow-up has separate draws and cannot change the original decision.

From the repository root, verify the public analyses offline with Python 3.12 or later.

```sh
python -m experiments.transfer.analyze
python -m experiments.transfer.placement
```

On a prepared GPU, one command runs the 17 configurations and the separate order check using the same weight cache. See the [instructions and output definitions](experiments/transfer/README.md) for resources and scoring.

```sh
python -m experiments.transfer --run
```

### First calibration study

The [4B pilot](experiments/fusion/results/4b/) contains 2,880 responses from four checkpoints on 24 science problems. When the model could show work, adding a three-line report reduced accuracy by 21.5 percentage points after multi-teacher distillation, 10.4 after mixed RL and 2.1 after task arithmetic. A one-line compliance gap fell from 84.7 to 1.4 points after a wording change. These are exploratory results. No proprietary model was evaluated.

#### Reproduce the pilot analysis

From the repository root, with Python 3.12 or later, run

```sh
python -m experiments.fusion.profiles --check
python -m experiments.fusion.reproduce
```

The first command checks contrasts against [published scores](experiments/fusion/published/scores.csv). The second checks the pilot and follow-ups from public question-level counts. Both run offline. The [study notes](experiments/fusion/README.md) give the sources, the benchmark ordering and the interpretation of each column.

#### Run the paired science pilot

```sh
python -m experiments.fusion.pilot                    # show the plan
python -m experiments.fusion.pilot --size 4b --run    # one prepared GPU
python -m experiments.fusion.pilot --size 4b --score-only
```

The primary run uses three presentation rules. Two separate [follow-ups](experiments/fusion/followup.md) test requests for one-line answers. Only `--run` loads weights. The pilot estimates measurement noise and checks the design. The released problems are unsuitable as a confidential evaluation set.

## Development and data

```sh
uv sync
uv run python -m pytest -q
uv run ruff check .
uv run openbench data status
```

Use the data commands in [the study notes](experiments/fusion/README.md) to archive a completed run and verify its manifest. The storage CLI in `src/openbench` handles checksums and private dataset transfers.

[MIT license](LICENSE) covers the project code. Model weights and benchmark resources retain their own terms.
