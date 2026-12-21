# Sensitivity to the choice of teacher

The original teacher comparison uses an equal mixture. [Wu et al., §3](https://arxiv.org/abs/2608.27409v2) train with teachers specific to each domain. Before seeing any teacher output we specified one descriptive check, after inspecting the 4B pair and Tülu. It uses only the existing public agreement matrices and cannot change the original decisions.

For the 4B and 8B Qwen3 releases, associate physics with the science specialist, mathematics with math and Python with code. We have no clear subject match for operations or for the 9B visual teachers. SmolLM3 lacks a science teacher and a mixed-RL comparator. Use all 18 short test templates in the three matched domains. Real training prompts and our evaluation questions differ. These mappings are hypotheses.

Calculate the advantage of MOPD over each of mixed RL, parent and merge in distance to the assigned teacher. Compare with the mean of the same advantages measured against the two other subject teachers on the identical prompts. Subtract that mean to measure whether any advantage is larger for the assigned teacher. Report matched, other and excess, separately by size and comparator, without treating any as a new selection rule. Positive excess can occur even when the student is farther from the assigned teacher.

Use the primary decoder and 10,000 paired stratified bootstrap samples of six whole templates per included domain. Reuse the first three strata of the original resamples, renormalized to weight each domain equally. Report unadjusted two-sided 95% intervals. No additional inferences or tuning.
