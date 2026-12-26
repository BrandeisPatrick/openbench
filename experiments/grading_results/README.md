# Can we tell whether a program or a program plus AI supplied the training signal?

**The blind detector abstained on all six hidden fits and all eleven unchanged-weight controls.** If forced to choose, it identified AI involvement on 2/4 AI-assisted fits and recognized 1/2 program-only fits. Its nearest examples matched the learning procedure on 6/6. The held-out decisions fail the [primary criterion](../factorial/protocol.md). This result does not establish any training label for Claude.

[Blind receipt](https://github.com/BrandeisPatrick/openbench/commit/5dcc48452b87587ca32f2a5a8d346c5515d376bb) · [Decisions](results/decisions.csv) · [Full summary](results/summary.csv) · [Input changes](results/training.json) · [Control analysis](exploration.md) · [Reproduce](replay.md)

Run `python -m experiments.grading_results` from the repository root with Python 3.12 to check all reported observations, diagnostics and simulations. This offline command does not rent a GPU or contact any model endpoint. The original training code is [pinned here](https://github.com/BrandeisPatrick/openbench/tree/157f246d228680c888c82cf1b5d5bd2d9f65a558/experiments/factorial).

## What changed during training

Both graders assessed the same 4,096 training answers from Qwen2.5-1.5B-Instruct. Rescue changed inputs on 383/512 questions under either learner. Bonus changed supervised weights on 215 and DPO preferences on 169. The mean preference gap increased on the sampled training pairs of every fit. Under the earlier zero threshold Bonus would have changed DPO preferences on just nine questions. This is an [input calculation](results/zero_cutoff_inputs.json) with no counterfactual training.

| Sealed comparison | AI hits | Program hits | Wrong | Abstentions | Forced correct |
|---|---:|---:|---:|---:|---:|
| Primary | 0/4 | 0/2 | 0 | 6 | 3/6 |
| Five-feature baseline | 1/4 | 0/2 | 1 | 4 | 3/6 |
| No parent or grading decisions | 0/4 | 0/2 | 0 | 6 | 3/6 |
| Calibration on the other learner | 0/4 | 0/2 | 0 | 6 | 3/6 |
| No explicit length features | 0/4 | 0/2 | 0 | 6 | 4/6 |

With the primary detector, all three held-out DPO fits had an AI-assisted neighbor. All three held-out supervised fits had a program-only neighbor. Relaxing only the radius cannot give more correct calls than forced classification. The 0/11 control flags contain no evidence of specificity because the detector abstained throughout. Omitting one test template at a time yielded at most one call among six, on the DPO Rescue fit in two of the sixteen deletions.

**Directional diagnostic.** On the original wording all six DPO policies increased the association between grades at the specified threshold, contrary to the predicted decrease for Rescue and absence of change for Program. All six SFT fits had no call. No fitted model triggered a call on the rewording. Selecting from three or four candidates by Rescue produced the negative direction on the original wording without changing weights. [Counts and exact tails](results/interactions.csv).

## Further checks after opening the labels

* [Matched comparisons](comparisons.md) recover the order of all three rules in four matched training groups and three groups with unchanged weights. The rule uses the known group composition. It fails on most reworded comparisons. A separate bound tests the narrower hypothesis of selection from four proposals drawn from a specified model.
* [Parser and sampling sensitivity](exploration.md#how-much-depends-on-the-final-box) show that accepting the last correct numeric box despite trailing text erases the apparent separation.
* [Synthetic distributions](response_control.md) measure how often the unchanged detector recognizes specified effects of selection. None of the 256 simulated panels passes the trained-target criterion at weight four.

## Calibration before fitting

The [protocol](../factorial/protocol.md) distinguishes a grader that can rescue program failures from one that can add a bonus on program passes. Both effects require different grades for answers to the same question. We checked this on development problems before training. Each row below covers 48 prompts (24 problems in two wordings), 16 replies per prompt. All four datasets are diagnostic.

| Development condition | Both fail | AI only | Program only | Both pass | Rescue prompts | Bonus prompts | Capped |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial | 24 | 645 | 0 | 99 | 15 | 0 | 335 |
| Brief | 317 | 442 | 0 | 9 | 47 | 0 | 9 |
| Format | 321 | 407 | 11 | 29 | 45 | 3 | 64 |
| Option | 242 | 514 | 1 | 11 | 44 | 0 | 36 |

A Rescue prompt has an AI-only pass and a double failure. A Bonus prompt has a program-only pass and a double pass. These sufficient conditions for variation measure support for the intended effect. They do not count the comparisons made in DPO.

**First failed check.** Under the [initial instrument](https://github.com/BrandeisPatrick/openbench/tree/26fda0d723a32b270c799245b677fa43f4a31bf1/experiments/factorial) the AI approved all 99 program passes. The two rules Program and Bonus are identical on these observations.

**Second failed check.** We [specified](https://github.com/BrandeisPatrick/openbench/blob/ee4fb88b2b9b943c136bcc7535e2326454b93a4b/experiments/grader_calibration.md) a paired-label measurement and three generators before collecting their replies. Format won the support comparison. On 96 constructed cases the AI correctly accepted 32 justified answers and rejected 16 wrong results. It also approved all 32 bare correct results and all 16 unfinished equations, missing the target of 14 correct per group of 16. Reversing the label order did not resolve this. A separate AI assessment in the authoring session, with automated grades hidden, agreed on 64/96 for each instrument. Agreement in the AI-only cell was 17/48 initially and 5/34 on Format. Each inspection used a stratified sample with backfill. The rates do not estimate population accuracy. No human supplied labels.

No training, test or reserve replies entered this development stage. None of these grades was used for training. After inspecting the results we explored a higher margin and a program gate on development replies. We ruled out a program gate because it could impose the pattern we want to attribute to the AI. These exploratory checks motivate a separate [rubric check](../grader_rubric.md).

## Verify offline

From the root, run `python -m experiments.grading_results.development` and `python -m pytest -q tests/test_grading_development.py`. The [observations](development_items.csv) omit response text. Columns include the two label margins when available, binary grades, numeric parse category, stop reason and token counts. [Audit decisions](audit.csv) and [constructed cases](fixtures.csv) provide the inputs for the two diagnostics. Earlier acquisition code is pinned above.

## Rubric diagnostics and final choice

The [decomposed grade](https://github.com/BrandeisPatrick/openbench/blob/2c7e0c8dc36710b3cdbf9e63803a45de2430097b/experiments/grader_rubric.md) required three positive AI decisions. At zero margin, the development sample agreed on 74/96, and the judge still approved every bare box and unfinished equation in the constructed cases. After these observations we chose a margin cutoff of eight on each question and reapplied the same support criterion to the five conditions. The in-sample agreement on the earlier Format audit rose to 89/96. Short had the best support. See the [original five conditions](rubric_summary.csv) and [all numerical measurements](rubric.json.gz).

**Fresh validation.** We [froze the threshold and instruction](https://github.com/BrandeisPatrick/openbench/blob/fa6c98ef72d2f67ccbcdd902be832120a4d33480/experiments/grader_check.md) and collected 768 replies with independent draws on the same 24 problems. Counts in order 00, 01, 10, 11 were 562, 44, 29, 133. Of 48 prompts, 21 supported Rescue and 13 supported Bonus, including seven that supported both. Four of 416 capped replies passed the AI check. It got 160/160 constructed checks right.

**Limitation.** The [separate authoring AI assessment](validation_audit.csv) agreed with the judge on only 69/96, split 21/24, 24/24, 0/24 and 24/24 across the four cells. Every sampled program-only pass appeared justified on inspection. This sample was balanced by cell and cannot estimate overall accuracy. A grader's errors can become part of the training signal. The blind experiment concerns this particular AI grader. A Bonus effect cannot be interpreted as evidence of better explanations. No additional threshold or instruction was selected.

Run `python -m experiments.grading_results.rubric` and `python -m experiments.grading_results.validation` to reproduce these checks from the anonymized records. For acquisition use the linked historical revisions. The final instrument is in [grader_check.py](../grader_check.py). The [input comparison and length sensitivity](exposure.md) are secondary diagnostics.

[Conditional sensitivity calculation](sensitivity.md) · [Replay and information boundaries](replay.md). The sensitivity table simulates the directional diagnostic on development frequencies. It contains no fitted policy outcomes.
