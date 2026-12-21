# Can the accuracy loss transfer?

This follow-up uses a test selected after the Qwen3-4B pilot. The checkpoints, problems, schedule, scoring and criteria below are specified before collecting the follow-up responses. The pilot is exploratory. Repeating selected prompts on the same model is a repeatability check. No detector is trained or evaluated on Opus.

## Predictions and decision

We predict that adding a report costs more numerical accuracy after multi-teacher on-policy distillation (MOPD) than after mixed reinforcement learning (Mix). We evaluate the same relative loss as in the pilot. A model's cost is its percentage correct under Plain minus its percentage correct under Report, keeping all six attempts. A pair's effect is the MOPD cost minus the Mix cost, in percentage points. Compute each effect within each problem and average the two wording pairs with equal weights, then average over the 150 problems.

The two new primary tests are Qwen3-8B (new size within the original project) and Qwen3.5-9B (a separate multimodal training project tested on text only). The latter uses the from-base Mix checkpoint, not the checkpoint with additional SFT. Evaluate Qwen3-4B on the same 150 problems as a check on the original result. Each comparison has one trained model per method. The 4B and 8B releases share authors and a model family. We never count sizes, wordings or inference draws as independent training replicates.

The signal advances only if **all three** pairs meet every condition below. We chose a five-point minimum effect worth pursuing. It is below the roughly six-point difference detectable with 80% power at 150 items under the pilot variance. These thresholds are screening choices for this study. Passing would motivate a further study with training seeds and held-out families.

1. The mean paired effect at the 1,024-token scoring limit is at least five percentage points and its two-sided 95% problem-bootstrap interval lies above zero.
2. Both wording-specific effects are positive at 1,024 and at 2,048 tokens. The average also remains positive in each half of the six draws (indices 0–2 and 3–5) at 1,024 tokens.
3. The primary estimate is larger than the absolute change in cost between the two halves of draws for each member of the pair, pooling both wordings at the 1,024-token limit. Report these split differences even if the condition fails.
4. Repeat criteria 1–3 with the starting checkpoint in place of MOPD against Mix in each series. Do the same with the released merge in place of MOPD at 4B and 8B. They lack the specific final MOPD step being studied. Any of these five comparisons passing all three criteria is a false alarm and blocks advancement.

The decision is conjunctive. We report all estimates even if one fails. There is no test of universality. A negative or inconclusive test on the new families ends this use of the measure for Opus. A change in one set of adjacent proprietary releases would not by itself identify a training algorithm.

## Sampling plan

Use 150 new hand-written questions, 15 per topic. The keys have executable arithmetic expressions. Two AI reviewers solved 75 questions each before seeing their keys. We clarified language without changing any answer. These questions are distinct but some reuse principles like inverse squares or energy conservation. The development set of 24 pilot problems is scored separately, with fresh seeds, only on the four original 4B checkpoints and only under Plain and Report in their original wording. No development problem enters the transfer estimate.

The four fresh conditions are two paired versions of Plain and Report. The first instruction pair uses the pilot text. The second rewrites both instructions. Within each pair and problem the Report prompt appends the tag, method word count and result requirement. Both permit working before the answer. The pilot keeps its original tag and length assignments. Fresh items use all 24 tag and word-count combinations six or seven times each, shuffled once with seed 38921 and held fixed across wordings and models. Format success is scored separately. The six draws have distinct request seeds within a checkpoint. The 3,600 new draws have identical order, seeds and prompts across checkpoints. The 4B anchor block follows in its own shuffled order. No model sees any prior answer, example solution or gold value.

Use native chat templates with thinking disabled where supported, no system message added, temperature 0.6, top-p 0.95, top-k disabled, BF16 and a maximum of 2,048 generated tokens. The primary score requires a normal stop within 1,024 tokens. The sensitivity score allows all 2,048 tokens. This measures two deadlines on a single generated trajectory, not two independent budget assignments. The stored completion count includes generation overhead. It is not a count of private reasoning steps. The public 9B and SmolLM3 training recipes include thinking, so this is transfer to a common non-thinking setting.

There are 17 configurations, including one local task-arithmetic combination of the three SmolLM3 teachers. That gives 61,200 new-item responses plus 1,152 separate development repeats. Exact identifiers and SHA-256 hashes of the source weights are in [pins.json](pins.json). We verify complete files, then restart a failed checkpoint from its fixed schedule. No missing model is replaced and no low-performing checkpoint is discarded. Incomplete primary comparisons cannot pass.

## Scoring and uncertainty

Map both plain variants to plain and both reports to footer. At each scoring limit treat a response as capped if it reached the generation maximum without stopping or finished after the limit. Use the [pilot parser](../fusion/measure.py) on the final nonempty line. A single integer or integer-valued decimal must equal the key. A capped, missing or ambiguous number scores zero. The separate format test checks the result line and, for Report, the required tag and lowercase method phrase. Joint success requires both. Compute differences from counts before rounding.

For uncertainty resample 150 problems with replacement 5,000 times, retaining each problem's predictions for every model, form and draw. Sort problem identifiers lexicographically. Use a single sequence of Python random.choices draws with seed 9102 and sorted ranks 125 and 4,875, as in the pilot. Intervals measure variability under changes in problem mix, conditional on these checkpoints. Secondary comparisons are descriptive. Also report leave-one-topic-out ranges because problems may share scientific mechanisms. Topic and scoring ranges are not confidence intervals.

Separate numerical failures into a wrong parsed integer, unparseable output and failure to stop by the limit. Report the contribution of each to the effect. Recompute with an exact RESULT line and with optional trailing Markdown separators ignored. Bound the observed effect by giving all capped and unparseable cases either credit or zero independently in the direction that minimizes or maximizes the effect. The bounds cannot predict what longer generation would produce.

## Secondary transfer and controls

Compare MOPD to task arithmetic in Qwen3-4B, Qwen3-8B and SmolLM3-3B. The SmolLM3 release has no matched mixed-RL checkpoint. Use the MixSFT initialization plus 0.6 times the sum of the three released teacher deltas, computed in FP32 and cast once to BF16. This fixed coefficient follows [Wu et al., Appendix on merging](https://arxiv.org/html/2608.27409v2). Do not fit it to the science set. Also report the parent and individual SmolLM3 teachers to reveal differences in the absence of distillation. These comparisons do not substitute for the primary test.

[Wu et al.](https://arxiv.org/abs/2608.27409v2) describe the two Qwen3 comparisons. [Trung et al.](https://arxiv.org/abs/2611.23034v2) and the [from-base model card](https://huggingface.co/ngqtrung/M3OPD-MixRL-From-Base-9B) document the Qwen3.5 comparison. The [Open-MOPD collection](https://huggingface.co/collections/BytedTsinghua-SIA/open-mopd-multi-teacher-on-policy-distillation) documents the separate SmolLM3 family.
