# An unchanged-checkpoint control

We discovered an exact overlap in the model revisions while collecting the replication. This supplementary check was written before the 9B jobs and before looking at replication scores. It cannot change the [original decisions](protocol.md). It uses no additional queries.

The earlier Qwen3.5-9B parent and the starting 9B checkpoint here have the same weight, tokenizer and chat-template hashes. They received the same 48 situations, two wordings per task and four draws per prompt, with different inference seeds and prompt order in separate GPU runs. This is a control for changes in inference, not an independent model training run.

We take the later run minus the earlier run on the shared questions. Fix the 9B math, code and instruction specialists from the replication for both measurements. Check the relative instruction score on rewriting, the mean over the three designated specialists, and the [transfer score](transfer.md) without specialists. Each opening enters all 16 paired cross-model comparisons on its own prompt.

Report each gap in points, the two wording estimates and a paired two-sided 95% interval from the original 20,000 Repeat resamples. We expect small changes. Flag an interval excluding zero on either side as a warning for that score, with no multiplicity correction. The intervals are correlated. Containing zero cannot establish equivalence. One comparison on one model cannot estimate a false-positive rate or correct for uncertainty in the training process.
