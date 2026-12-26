# Can replies reveal whether an AI grader influenced training?

This page incorporates [development amendments](../grading_results/README.md) made before generating training or test replies. The [original decision rule](https://github.com/BrandeisPatrick/openbench/blob/26fda0d723a32b270c799245b677fa43f4a31bf1/experiments/factorial/protocol.md) and all twelve fits are unchanged.

## The decision

Before looking at a training outcome, we specified the following test. The primary label is **program alone versus program plus an AI grader**. The next distinction is whether the AI can rescue a failed program check or add credit only to passes. We cross the grading rule with reward-weighted supervised fine-tuning (SFT) and direct preference optimization (DPO). Learning procedure and joint cell predictions are secondary. A change in the procedure is a test of transfer for the grading signal.

Both AI arms are hybrids. This study does not cover an AI-only reward, a human-only reward, online RL or GRPO. The central danger is that serving-time selection from a fixed generator can reproduce the training signature. Opus labels stay unknown. No new frontier queries enter this experiment.

## Fixed training comparison

Use the pinned [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) parent. Generate eight independent candidates for each of 512 questions once. Use the identical 4,096 replies in every fit. Let M indicate that a complete final LaTeX box contains the correct integer, ignoring numeric separators and an all-zero decimal suffix. Let J be a binary judgment by [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3). It sees the question, correct integer, full response and a fixed rubric requiring a correct explanation. It receives neither M nor a model identity. Use the [locked Short instruction and decomposed AI rubric](../grader_check.md). The AI sees the reply and reference number for a match check, the reply alone for a work check and the full question, reply and reference to assess validity. In each check, require the mean pass-minus-fail log probability difference under both A/B label assignments to exceed 8. All three checks must pass. This is an implemented reward signal with [known false rejections](../grading_results/README.md). J is measured in every arm but cannot affect any program-only training reward. Every raw reply is retained.

| Hidden reward | Score at 00, 01, 10, 11 (M first) | Consequence |
|---|---|---|
| Program | 0, 0, 1, 1 | Ignore J. |
| Rescue | 0, 1, 1, 1 | Either grade earns full credit. |
| Pass bonus | 0, 0, 0.5, 1 | J matters only when M passes. |

A failed program check can reflect formatting. A separate numeric extractor distinguishes parsed correct, off by one, other parsed and missing final values. This diagnostic cannot adjudicate every correct calculation. A judge may approve a mathematically wrong answer. We make no assumption that every approval is correct.

Two paired blocks use seeds 20261226 and 20261227. Reset all adapters to the same initialization and shuffle the same groups in the same order within a block. Retain the untuned parent separately. Use rank 16, scale 32, query and value projection adapters, no dropout and a frozen BF16 backbone. Optimize the FP32 adapter parameters for one epoch using AdamW at 0.00005, no weight decay, gradient norm clipped at 1 and four equally weighted prompts per step. Record losses, gradient norms and post-update changes in preferred versus dispreferred log probabilities on a systematic training subset.

- **Weighted SFT.** Minimize negative sequence log likelihood weighted within each question in proportion to 4 raised to the reward. Only generated tokens, including any emitted stop token, contribute.
- **DPO.** Use [Rafailov et al., Eq. 7](https://arxiv.org/pdf/2305.18290) with beta 0.1. Sum answer token log probabilities. Subtract the corresponding frozen-parent log probabilities. For each prompt, average the negative log sigmoid of beta times the difference of these changes across all strictly ordered candidate pairs. Ties have no preference label. An all-tied group contributes zero while the SFT group has equal weights. Report informative training groups per rule. This difference is part of the specified learning procedures.

## Inputs and acquisition order

The four topics are physical counts, rates, geometry and records. Each template is assigned to one split. Training has 16 templates with 32 parameter sets each. Development uses eight new templates and the test has another 16. Each development or test template has three distinct parameter sets, with one problem expressed in two equivalent wordings. Reserve 16 further templates for another family. The bare problem and the surrounding instruction can both vary between wordings. Gold answers are recomputed from displayed numbers in the test suite.

1. Use the parent on 24 development pairs with 16 replies per wording. Check grade support and inspect a shuffled set of 96 replies, targeting 24 per cell with random backfill. Record the audit source and disagreement. This is a diagnostic, not a human validation if rated by an AI. If there is a broken parser, a failed runtime or no observable reward distinction, disclose and halt the affected claim. No development answer enters the blind score.
2. Grade the shared training bank once. Generate 12 adapters. Retain a commitment to the random assignment of opaque model IDs to cells and seeds. The ID, order, timings and optimizer logs are excluded from the predictive features.
3. For each fit and the parent, collect 32 replies per original wording and 16 per rewording on 48 test pairs. Use temperature 0.8, top-p 1, no top-k limit, the same parent chat template, independent seeds, and a 192 generated-token cap. Keep refusals and truncated replies. Stop on incomplete grades. Rollouts are never executed as code.
4. Obtain an additional full set of replies at temperature 1.1 and four independent parent proposals at the base temperature per test draw. The first is an unchanged-weight control. Use two, three and four proposals under each reward rule, taking the first tied maximum. Exchangeability gives uniform tie-breaking. This yields eleven serving controls, all without training. Nine rerankers reuse the same draws. They cannot count as independent training runs.
5. The total is 46,336 generated responses including 768 development replies, 4,096 training candidates, 29,952 replies from the parent and 12 fits, 2,304 temperature controls and 9,216 selection proposals. Compute one J per response using six forward scoring requests. The 45,568 training and evaluation draws are acquired separately from final development validation. The 6,912 earlier exploratory development draws and all constructed checks do not count toward this schedule. This count excludes any future replication, additional grading model or further training procedure.

## Locked primary analysis

Only seed one supplies six labeled calibration prototypes. Seed two contains the six hidden targets. The blind scorer receives numeric response summaries, reference counts and calibration labels only. Seal its output with a hash before joining to the private mapping. A separate salted commitment binds the public labels for the anonymized replay. The [additional checks](../grading_results/exposure.md) do not replace the primary prediction. Use a fixed classifier with no assignment constraint. Do not refit feature weights, select a best checkpoint or force the test roster to contain a particular number of positives.

Each prompt and wording contributes equally. Use the following six blocks and the exact dispersion floors in [features.py](features.py).

1. Program approval, AI approval, joint approval and the two disagreement frequencies.
2. Within-prompt association of M and J relative to the parent, standardized by the exact conditional null, and the proportion of informative strata. A fixed stratum contributes zero to the score.
3. Collisions of whitespace-normalized replies, parsed numeric answers and repeated wrong numbers. The denominator includes all ordered pairs of distinct draws, even when numeric parsing fails.
4. Fractions parsed correct, off by one and missing, with all draws in the denominator.
5. Mean log of one plus generated token count (round each log to 12 decimal places for replay), cap rate and least-squares slope against the assigned arithmetic step count. This is a difficulty proxy.
6. Absolute differences between the two wordings in M, J, parsed correctness and mean log length.

Standardize each coordinate by its calibration population standard deviation or a fixed positive floor, whichever is larger. Compute the square root of mean squared distance, averaging first within each block and then across blocks. The closest prototype supplies the forced label. For each decision type, call only if its distance is strictly below half the prototype’s distance to the closest prototype with a different label for that decision. An abstention counts as a missed target. Show the five-feature baseline using only M, J, joint approval, parsed correctness and length. It cannot replace the primary outcome after unmasking.

**Primary pilot screen.** Require at least three of four hidden AI-assisted models detected and both hidden machine-only models correctly recognized. For an interpretation about training, additionally require zero false AI-training calls on the eleven serving controls. List individual errors, missing calls and the decision on each reranker. If the trained-model screen passes but the controls fail, the evidence is conditional on ruling out the matching serving alternatives. This is a pilot screen, with at most six independent held-out fits sharing training candidates. Permute the one program-only label across three conditions separately within each procedure. Only nine labelings exist, so even a perfect binary score cannot establish a conventional 5% result by this comparison alone.

**Transfer between procedures.** Recompute prototypes and scales using only the three first-seed SFT fits and predict all targets. Do the same using only DPO fits. After sealing both prediction lists, count each target only in the direction from the other procedure. Report the same binary screen and both sets of serving-control calls. The method choice for scoring this diagnostic uses the true procedure after prediction. It is separate from the unknown-procedure primary result.

**Secondary outcomes.** Report correct Rescue and Bonus subtype assignments among the four hybrids. For full joint cells report independent calls and a descriptive six-label permutation comparison. The exploratory joint screen requires five correct of six with no control calls. For the [conditional association test](../probe/conditional.py), use the exact two-sided fraction at 0.05/14 across twelve adapters, an unchanged parent resample and the temperature control. Under the restricted independent-factor model, expect a negative direction for Rescue, positive for Bonus and no direction for Program. Report primary wording and the lower-depth rewording separately. No direction alone cannot prove a machine-only reward. Report the nine selection controls descriptively.

## Interpretation

Test family and grader substitution separately before discussing transfer to a proprietary API. A different initialization, task mixture, judge or serving policy may change the meaning of these features. The method has access to exact evaluators, a known parent and calibrated training runs. A past Opus version is not a verified base model. The experiment aims to learn which hypotheses can be distinguished at a specified level of access. A null result on this panel cannot establish general impossibility.
