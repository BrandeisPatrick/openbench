# Can an earlier contrast replace the teachers?

This is a supplementary analysis of the Repeat panel only. We designed it while the new acquisition was running, before reading any responses or scores from that acquisition. We know the results of the earlier projects. It was not part of the [original protocol](https://github.com/BrandeisPatrick/openbench/blob/877d38de9b020a0a6ae1588cc7959816aeece9a9/experiments/replication/protocol.md). It cannot affect the primary decisions. It makes no additional model calls.

## A fixed comparison

Can two earlier projects supply a useful reference for a third? Take the 48 shared situations, the two original rewrite instructions and four draws per prompt. For each exact prompt use the [three representations](../evidence/routing/features.py) from the first opening study. For each source group compute the feature mean of its student minus that of its task-arithmetic merge. The earlier Qwen3 models used a released merge, and the SmolLM3 merge was reconstructed. Use one quarter each for Qwen3 4B and 8B and one half for SmolLM3 3B, weighting the two projects equally. This direction uses both projects' students and merges, without querying specialists or using teacher labels for the new checkpoints.

For each new checkpoint on the same prompt, take the inner product of its mean features with this direction, averaged over representations and multiplied by 100. Equivalently, subtract mean similarity to each source merge from mean similarity to its student, using all 16 draw pairs per comparison. We keep the representations, project weights, prompts and definition fixed. The earlier three-task test used a contrast against mixed RL on different prompts.

## Reporting

Compare each of the two 80-update students with the parent, mean and sum at every new size. Give the six pooled differences with sizes weighted equally. Include three changes without distillation as controls, comparing the mean and sum with the parent and the sum with the mean. Both student types underwent multi-teacher distillation. A reference aligned with the difference between two open projects need not capture distillation as opposed to merging, shared phrasing, or a change in general style.

For all nine pooled estimates, resample the same situations and prompts together across sources, targets and sizes using the [Repeat resamples](analysis.py). Give ordinary paired 95% intervals and descriptive Bonferroni intervals using ranks 83 and 19,917 of 20,000, rounding outwards for nine comparisons. Also report estimates by size, wording and source project. Use a common flag for students and controls, requiring a positive adjusted lower bound and positive estimates at all three sizes and on both wordings pooled across sizes. Count values within 0.000001 points of zero as zero. A useful ordering would flag all six student comparisons and no controls. We will show all comparisons regardless of the outcome.

The earlier study is part of the design. The situations are reused, the source and target models differ in multiple ways, and there is only one new training project. These are exploratory comparisons. They test transfer across projects on identical prompts. There is no test on a new prompt, a proprietary model, or an independent training seed.
