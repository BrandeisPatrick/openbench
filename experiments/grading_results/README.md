# Can we tell whether a program or a program plus AI supplied the training signal?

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
