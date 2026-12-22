# Can responses identify a post-training strategy?

## Scope and timing

This is an exploratory reanalysis of existing measurements. The investigator has seen the earlier OpenBench results and published comparisons in [Li et al.](https://arxiv.org/abs/2609.35347v1). This plan specifies the following new predictions before calculating their scores. Holding a project or a size out of fitting does not erase that knowledge. A prospective blinded study would need new training runs. No additional inference or training is part of this analysis.

We ask how to diagnose a change and how that diagnosis might help someone choose a training intervention. We do not assume a break at any release number. A new pretraining run, an interaction between the base and post-training, or a different generation policy could all resemble a change of recipe. Never infer an Opus procedure from the following exercises.

## Matched updates across projects

Use the 48 shared problems of the [first opening study](../evidence/routing/protocol.md) and the [repeated panel](../replication/protocol.md). Use the existing two instructions and four 64-token samples per task. The reader sees the first 128 normalized characters including short or empty openings. Do not supply teacher responses. Use the mean of the three previously specified [text kernels](../evidence/routing/features.py).

For each task, measure the following three quantities for an update from a starting checkpoint to a candidate. Average each quantity over problems.

1. Change in mean similarity between different draws under the same instruction, averaging over instructions.
2. Change in mean similarity between draws under the two different instructions. Cross all draws. Wording and position change together.
3. Half the unbiased squared maximum mean discrepancy between starting and candidate openings for identical prompts. Use different draws for the two within-model terms. Use all cross-model pairs for the cross term. Average over instructions. A negative estimate is allowed.

This gives nine features with no standardization. Also score the candidate alone using its two absolute similarities per task. Those six features do not require a known starting checkpoint.

Three separate prediction problems use the same rule.

* Multi-teacher on-policy distillation versus mixed reinforcement learning. Hold out both Qwen3 releases of Wu et al. together, or the Qwen3.5 model pair of Trung et al. The latter project trained on multimodal tasks. Here all requests are text.
* Multi-teacher on-policy distillation versus a weight merge. The three projects are the Qwen3 releases, Open-MOPD SmolLM3 and the Qwen3.5 releases of Li et al. For Li et al. use the 80-update ordinary label-routed student and the sum of three task vectors. An additional test substitutes the arithmetic mean of teacher weights, keeping fitted prototypes fixed. Merge strength varies across projects.
* Preference optimization versus final RL. Train on Tülu and test on Olmo, and reverse. Use SFT to DPO and DPO to final as released. They are stages in a sequence and do not start from the same model. The two releases are related projects.

Use a Euclidean nearest-centroid classifier trained on all other projects in the respective problem. First average within a project, then equally across training projects. Classify each test update separately and also ask which way to assign the two labels if there is exactly one of each. The latter minimizes the sum of squared distances. A tie is unresolved and earns no credit. Treat a merge as an out-of-menu example for the mixed-RL comparison. Score the two Wu merges against only the other training project. Never turn a compulsory label for such a model into an assertion about its training. Check the two halves of the 48 problems separately, keeping the first or last six in every topic and refitting. Training and test models share a problem set. Report both halves even if the answer changes.

## Recovery within a controlled release

Use the [released numerical records](https://github.com/LiXin97/DN-MOPD/tree/7a973203a765f6d54ec6e5457debd5015f90b667/reproduce) of Li et al. All labels and recodings use their model table. Hold out a whole Qwen3.5 size at a time, including its specialists, training seeds and both caps. Fit class means on the other two sizes, equally weighted. Use the nearest mean in squared Euclidean distance. Models are predicted one at a time. Do not force one of each label across a test group.

The main measurement is a six-dimensional vector of percentage-point accuracy changes from the released initial checkpoint of that size. AIME 2025 and 2026 use 64 graded draws per item, LiveCodeBench v5 and v6 use six, IFEval and IFBench use 16. Average over items in each suite first. Use the authors' main evaluation cap of 16,384. No teacher, fit-time answer text, or training metadata enters the features. Report four balanced problems separately.

1. Which single teacher supplied all feedback during 80 updates of on-policy distillation? Math, code, or instruction following.
2. How were specialists combined? Task arithmetic with coefficient one, offline sequence distillation, or ordinary label-routed on-policy distillation. These published runs differ in compute.
3. How was the teacher selected during 80 updates? A uniform probability pool, the dynamic router, or a domain label.
4. Did the update use unit weights or adaptive domain normalization? Use the three student seeds per method and size, counting seed 42 only once. Reserve the instrumented seed-42 unit-weight rerun as a control.

Use the authors' primary seed 42 for the first three problems where applicable. The label-routed student recurs across problems. Report the following checks.

* Replace the six changes with the six endpoint accuracies, the single mean change, or the six changes centered by their mean. Also test the six changes in cap-hit rates on their own.
* Switch both endpoints to the 8,192-token cap at prediction time only. Count changed predictions with identical model identities. Also refit and test entirely at 8,192.
* Substitute the mean merge in problem 2. In problem 4, also score the same-seed rerun, both 160-update continuations, the fixed (2, 1, 0.25) policy and fixed initial multipliers. Score single-component fixed controls where available. Neither fixed approximation performs online normalization. A forced choice for the adaptive class on those controls undermines an interpretation as an adaptive detector.
* Evaluate paired stability with 2,000 whole-item bootstrap resamples, preserving shared problems, all models, both caps and training draws within each suite. Refit on each resample. Report percentile ranges for the count correct. They do not quantify generalization to new training projects. Counts, confusions and controls take priority over nominal significance.

## Does a diagnosis help a tuner?

The following are separate tests on the seven 80-update on-policy alternatives with the same training seed and prompts per size. They are the three single-teacher students, pool, dynamic, label and domain-normalized label. The first suite in each domain is AIME 2025, LiveCodeBench v5 and IFEval. The second is AIME 2026, LiveCodeBench v6 and IFBench.

1. Forecasting. Train seven prototypes on the other two sizes, using only the first suite of each domain for identification. Use the prototype selected for an anonymous update to predict its three changes on the second suites, using the other sizes' mean changes. Compare mean absolute error with always predicting zero change, carrying over the first-suite change within domain, the training mean across all recipes, and giving the predictor the true method label. Evaluate the reverse direction separately. Score the three held-out sizes equally. These are retrospective splits of public benchmarks.
2. Selection. At 2B, pick the recipe with the largest improvement for each first suite. Evaluate the selected recipe on that domain's second suite at 4B and 9B. Compare with choosing the corresponding single teacher, the best overall recipe across all three first suites at 2B, and uniform random selection in expectation. Report mean improvement over the initial checkpoint and regret relative to the best of these seven on each target. Average ties. Reverse the suite direction as a check. Gains concern this menu, training schedule and benchmark mix.

## Interpretation

A strong result requires more than a ranking among alternatives. Look for generalization to a different training project, exclusion of plausible decoys, stable labels when only inference changes, and predictive value beyond simple baselines. These are diagnostic tests, not a binary discovery rule. No number of resampled questions supplies an independent training recipe. A future test should vary pretraining with downstream training held fixed, vary post-training on each of those bases, and include unchanged models under new inference settings. Until such a test succeeds, apply the approach to frontier releases only as a description of observed changes.
