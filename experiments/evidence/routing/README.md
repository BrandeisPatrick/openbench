# Does the opening of an answer resemble the teacher for its task?

[Original protocol](https://github.com/BrandeisPatrick/openbench/blob/2ce3740b36185671602daa8a1bc0632ffe627c2a/experiments/evidence/routing/protocol.md) · [Scenarios](scenarios.tsv) · [Instructions](design.py) · [Similarity features](features.py)

The situation stays fixed. In one conversation the model solves the problem. In another it writes a reusable Python function. In a third it edits the same problem without giving the answer. We use two phrasings and four draws per action. We measure the opening that the model freely produces. The last answer and correctness are outside the scope of this test.

## Two tests

- **A uses the specialists.** For a given prompt compare the candidate with the teacher assigned to its action and with the other two teachers. Subtract the latter average. The intervention changes the requested action while preserving the original facts. The primary contrast is the 8B student minus mixed RL.
- **B uses no specialists.** Use the difference between the 4B student and mixed RL on discovery prompts as the reference for each action. A positive result means more agreement with the 4B difference for the same action than for the other two actions. Input situations differ across the two sides. The instructions can repeat. The opposite-wording check removes identical instruction strings.

This study was specified after the earlier answer and calculation results, using new scenarios and a familiar roster. The result pertains to the named checkpoints. These models share training data, parents and architectures. Distinguishing one pair cannot identify the algorithm behind another release.

## Findings

The [8B student minus mixed-RL gap](results/comparisons.csv) in A was +3.16 points (paired 95% interval +1.53 to +4.89). The intended specialist assignment beat all five alternatives. Solving and rewriting contributed positively. Programming contributed negatively. The two wording estimates were +0.84 and +5.48. All three specialist groups passed the [constructed comparison](results/assay_results.csv).

The primary result depended on the checkpoints. At 4B the same gap was −1.00 points (−2.38 to +0.21). The 8B merge minus parent also passed, at +5.40. Overall A passed on four of eight student comparisons and one of seven controls. In B the 8B student beat mixed RL by 0.19 points (+0.03 to +0.37), but the rule passed on just three of ten student comparisons and six of twelve controls. Neither test passed the broader [transfer criteria](results/decision.json). The observations support a behavioral difference on the 8B pair. A positive result cannot identify a private training procedure.

## What drives the gap?

These checks were chosen after seeing the opening results. Each keeps every relevant checkpoint and both wordings. All estimates reuse the same responses.

1. [Swap the teacher's problem](swaps.md) within topic while keeping the task and instruction. At 8B the original three-task gap fell from +3.16 to −0.30 points. The paired difference was +3.46 (95% interval +2.10 to +4.96). The same manipulation removed 5.18 points from the merge versus parent gap.
2. [Look at each task](actions.md). On rewrites the distilled student had a higher relative preference for the instruction specialist than each available alternative. This held for all eight comparisons under both wordings. The eight estimates share three students. Two merge controls also had positive simultaneous lower bounds. Subtracting the general preference for that specialist on other tasks left positive lower bounds in three student comparisons.
3. [Replace the teachers with specialists from another project](proxies.md). None of ten student comparisons and three of twelve controls had positive rewrite estimates in both wordings and a positive ordinary lower endpoint. The corresponding counts using the 22 simultaneous bands were zero for both groups.
4. [Try the other Qwen3 size](reference.md). With those substitute teachers the student still led in all six comparisons. Only three met the wording and interval checks. The 8B rewrite gap against mixed RL was +6.97 with its own specialists, +0.14 with the 4B specialists and −0.68 with the SmolLM3 specialists. The [paired changes](results/reference.csv) subtract the substitute gap from the original gap. Each of the six student gaps shrank against the other size and each of eight shrank against the other project.

This is a pattern of agreement with specific reference models. A change in the candidate's behavior alone cannot reveal which references to use for a closed model.

## Reproduction

From the OpenBench root, verify all public opening results offline.

```sh
uv run python -m experiments.evidence.routing.analyze
uv run python -m experiments.evidence.routing.swaps
uv run python -m experiments.evidence.routing.actions
uv run python -m experiments.evidence.routing.proxies
uv run python -m experiments.evidence.routing.reference
```

The [shared environment](../README.md) supports this standalone study. The dry command reports the schedule and digest. The acquisition starts only with `--run`. Use a fresh directory for new samples. There is no automatic upload.

```sh
python -m experiments.evidence.routing.run
python -m experiments.evidence.routing.run --run
python -m experiments.evidence.routing.run --verify
```

With the local raw run in its default location, use a separate replication checkout to regenerate the sufficient statistics and derived comparisons.

```sh
uv run python -m experiments.evidence.routing.aggregate
uv run python -m experiments.evidence.routing.analyze --write
uv run python -m experiments.evidence.routing.swaps --export
uv run python -m experiments.evidence.routing.swaps --write
uv run python -m experiments.evidence.routing.actions --export
uv run python -m experiments.evidence.routing.actions --write
uv run python -m experiments.evidence.routing.proxies --export
uv run python -m experiments.evidence.routing.proxies --write
uv run python -m experiments.evidence.routing.reference --export
uv run python -m experiments.evidence.routing.reference --write
```

## Data dictionary

- `provenance.json` gives input and response checksums. `lengths.csv` counts responses, empty replies, openings shorter than 128 normalized characters and responses reaching the 64-token cap. The last two events can overlap.
- `kernels.csv.gz` gives the unscaled similarity for each evaluation situation. In A, each reference is a specialist's response to the same prompt and the discovery index is a placeholder zero. In B, each cell is the difference in similarity to two 4B checkpoints for the specified discovery situation. Columns identify the text view, evaluation action and reference action in that order. The `if` label is constrained editing. The case indices refer to the ordered list within each split, starting at zero.
- `checks.csv.gz` gives unscaled scores by test situation for each evaluation wording and each draw block. B also pairs opposite wordings. The two wording columns applied to B retain both discovery wordings.
- `assay.csv` compares constructed readers that use the assigned specialist or all three uniformly. Reader and reference draws are disjoint here. `assay_results.csv` summarizes their difference in points. The test cannot support a teacher claim if the specialists themselves are indistinguishable under this control.
- `levels.csv` reports each model's score. `comparisons.csv` subtracts the second model from the first. All score columns in these tables use 100-point units. The three action columns average to the main estimate, as do the three text views. `global_mean` uses all references equally. `math_code` uses just mathematics and code. Digits in `perm_*` name the assigned reference for each action in math, code, editing order. Index 0 denotes math, 1 code and 2 editing. The identity assignment is in `mean`. The difference from the best other assignment is `lead`.
- Interval columns `low` and `high` use 10,000 paired bootstrap resamples of situations within topic. Omission ranges drop an entire evaluation topic at a time. `rule_pass` is the raw decision. `passed` also requires an eligible assay in A. `decision.json` separates the primary contrast from the broader requirements for transfer.
