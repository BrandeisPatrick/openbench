# What changes if the interface requires a choice?

This diagnostic follows a failure of the response format. In the original short 8B test, 25,849 of 27,648 mixed-RL responses and 16,301 of 27,648 MOPD responses lacked a valid final choice. Most hit the 24-token cap. We have seen the 4B and 8B pairs, Tülu and Olmo. We have not inspected 9B results, parent or merge results, teacher outputs, or any crossed calculations. This plan precedes any constrained inference. It cannot change any prior decision and supplies no new detector.

## Matched comparison

Use the same 96 test instances as the [calculation follow-up](../drafts/protocol.md), including the first four slots of all 24 templates. Use the 4B, 8B and 9B student and mixed-RL pairs, plus Olmo 3 Instruct SFT and DPO. The latter pair was chosen because it triggered a false alarm. These are eight named configurations. This is a focused comparison of the three targets and one known failure, not a new specificity test.

For each checkpoint, repeat every original short condition on this subset (13,824 requests) and every key, matched and swapped draft condition for the same reader. This includes 5,760 requests per Qwen checkpoint and 8,064 per Olmo checkpoint. Use exactly the same prompt text, drafts, tokenizer, template, cyclic rotations, seeds and sampling settings. Reuse the original relative order on the subset. Change only the response space and its length. Permit precisely the three bare uppercase tokens A, B and C via the vLLM allowed-token list and sample one token. Verify the single-token encodings, all output tokens and category mappings. The programmed length of one is a valid choice in this arm. No continuation or retry is allowed.

There are 161,280 new one-token choices. Include every request. Check the original prompt digests and the SHA-256 hashes of all source files and all matched records. Require the complete panel for reporting. Weights, activations, logits and probability scores are never used for measurement.

## Readout

Report the original and restricted versions of T, U, S and the previously locked score on the same 96 items. Always compare MOPD minus mixed RL and Olmo DPO minus SFT. For each pair estimate the change in its signed gap under the restricted interface. Use 10,000 paired template resamples in the original domain strata with the original ranks. Refit the original discovery contrast on the same independent discovery resample for both arms within each replicate. Show the invalid rate in the original arm.

For the drafts, report direct, key and own-calculation tracking, matched and swapped tracking averaged over writers and their half difference I. Compare I for mixed RL minus MOPD as in the follow-up. For Olmo give SFT minus DPO for the same sign convention. Report paired intervals on both interfaces and their difference. Include the actual levels of tracking. Separating a valid letter from an invalid reply does not establish that the forced letter is a meaningful mathematical decision.

Constrained sampling is an intervention. It changes the model's choice distribution, can force guesses, and removes the opportunity to explain before choosing. It does not estimate how the model would have answered with more time or a different prompt. Results are conditional on the specific API controls. The exercise is exploratory and the intervals are unadjusted.
