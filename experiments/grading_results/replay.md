# Independent numerical replay

The acquisition runs on a single prepared GPU. A separate Python process receives a numerical panel and only the first seed's labels. The procedure prevents the scorer from using target metadata by construction. The acquisition operator can in principle open a private file. There is no third-party custodian.

## Before opening the six held-out labels

Run these from the experiment repository with Python 3.12. The public panel uses fresh names. Each model ID beginning with A is a labeled example. Each T is a target. Controls indicate known alternative serving procedures. The public label commitment is salted to avoid guessing from the small set of possible assignments.

```sh
python -m experiments.factorial --verify --phase study
python -m experiments.factorial --score runs/factorial-v2/blind.json --root runs/replayed
python -m experiments.grader_access runs/factorial-v2/blind.json runs/limited
python -m experiments.grading_results.seal --prepare runs/factorial-v2 runs/replayed runs/limited
```

The last command checks predictions on both sets of names, then exports only the numerical panel, fixed plan and prediction receipts. Hashes for canonical data cover the compact sorted JSON bytes without a newline. File hashes include the newline. The latter refer to the acquisition files. Do not put the original assignment, private replies, adapter weights or acquisition logs in version control. Preserve the three anonymous files before joining predictions to labels.

## After recording the digests

```sh
python -m experiments.factorial --reveal PREDICTION_FILE_SHA256
python -m experiments.grading_results.release --release runs/factorial-v2
```

Use the acquisition prediction file digest in the receipt, not the public canonical digest. Release checks the training records, answer and grade alignment, downloaded adapter checksums and the agreement of both versions of the analysis. The new labels carry the public salt. They use names unrelated to any link to a specific private file.

## What readers can verify

```sh
python -m experiments.grading_results.development
python -m experiments.grading_results.rubric
python -m experiments.grading_results.validation
python -m experiments.grading_results.seal
python -m experiments.grading_results.release
```

The last two commands run on the public files alone. The first of the two needs only the sealed panel. The second checks the labels against their commitment, recalculates decisions, and independently reconstructs the panel from the per-draw data. These commands require no model download or network connection.

* `observations.json.gz` retains grade margins for both letter orders of each rubric question, the recorded program grade, numeric parsing status, token count, termination reason and the equality classes of the reply and number. The classes restart at each exact prompt for each policy. They preserve all equality comparisons, including repeated wrong values. Training candidates also have a binary program proxy mark. Readers can reproduce the AI threshold, grouping, reranking and features. They cannot independently regrade the original text from these data.
* `fits.json` contains numerical optimizer histories, margin checks and the runtime versions. The margin check is on a systematic training subset and is descriptive.
* `summary.csv` and `decisions.csv` give the binary decisions, forced choices, subtypes, controls and comparisons for every diagnostic. `scores.json` also includes the joint six-cell permutation calculation. Cross-procedure and same-procedure rows each check eleven controls against two calibrations. These 22 evaluations reuse the same eleven controls.
* `interactions.csv` retains the four grade counts in each wording and the directional test. `profiles.csv` gives the 20 coordinates. `training.json` and `fit_checks.csv` track what differed in learning.
* As descriptive checks, `paired_effects.csv` gives hybrid minus program contrasts within each seed and procedure. The scale is a fraction except for mean log length. `template_sensitivity.csv` repeats the fixed binary analysis after dropping each template's three test questions from every model and both wordings. This refits the scales and centers on the same first-seed models. These are sensitivity checks, not independent replications or confidence intervals.

## What the AI grader rejected

Inspection of the development sample after starting acquisition, before opening the targets, found that **all 29 program-only passes** in validation cleared both the work and reasoning thresholds. The printed-number margin was positive in every case, ranging from 6.53 to 7.94 against a cutoff of 8. The audited disagreements included 24 of these rejections and three double failures. All 27 failed only the printed-number threshold. The language model's log probability margin is a decision statistic, not a calibrated confidence.

We therefore report the same [diagnostic](margin.py) for the candidate bank and the served replies. `margin_checks.csv` lists failed components and counts program-only passes that would have received credit with a positive margin on each question. `zero_cutoff_inputs.json` compares the signals that the training procedures would have received using that earlier threshold. No weights have been trained on the alternative marks and no alternative prediction replaces a sealed decision.

## Candidate subsampling

[The three exact opportunity conditions](opportunities.md) give an independent check on the training-input comparisons. `opportunities.csv` reports the expected number of affected questions over uniform subsets of the original candidate slots. Only the row with eight candidates describes the performed fits.

## Retrospective diagnostics

`python -m experiments.grading_results` also checks the [single-score comparisons](exploration.md), [matched rules and alternative selectors](comparisons.md) and [simulation of the six-block detector](response_control.md). In addition to the public observations, the evaluation with a relaxed checker uses one binary flag per original answer indicating whether its last numeric box matches the gold answer. The flags can only be re-extracted with the original texts. The command `python -m experiments.grading_results.robustness --export-from runs/factorial-v2` verifies each original record against the anonymized release, then verifies the flag archive. Uniform half-sample calculations use only the original sealed tables.
