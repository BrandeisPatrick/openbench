# Does stopping behavior identify a recipe elsewhere?

This is the last diagnostic in this exploration. It follows the result that, at 860 calls per endpoint and with a matched companion, cap incidence classified more weighting changes correctly than accuracy did. We have already examined earlier results on all projects. This is a check against transfer failure, not a new validation cohort.

On the six suites compare the three directions of change in weighting using only the fraction reaching the cap per suite. Repeat at each cap, with no correction, the initial checkpoint, or the annealed companion. Use the same size and seed exclusions as in the companion study. Also fit at one limit and predict at the other.

For the [OpenBench science panel](../transfer/protocol.md) use the previously reported counts from all 150 new items, all four requests per item and all six draws. Exclude pilot repetitions. Compare multi-teacher on-policy distillation against mixed RL at Qwen3 4B, Qwen3 8B and Qwen3.5 9B. Hold out the entire Qwen3 project or the 9B multimodal project. A second task compares the students with merges on the Qwen3 pair and SmolLM3. The earlier project has no stable cross-project companion validated for this comparison.

Represent a model by 40 means, one per topic and prompt combination. Compare each endpoint separately with class means learned on the other project, then compare changes from the corresponding parent. Test the fraction stopped by the 2,048-token cap, the fraction not finished by a 1,024-token scoring deadline and mean log-length features (log of mean output tokens under the original 2,048-token limit). The shorter deadline rescores the same outputs. Include a reference using the corresponding numerical accuracies at the longer limit. Compute both individual classification and the ordering given one model of each kind in the target pair. Pair 2,000 resamples of problems within each science topic. Report degeneracy and ties.

Do not promote a stopping measure on the basis of the grade study alone. Spelling out the prediction menu, scope and alternatives takes precedence over selecting a high-performing subset.
