# Follow-up on answer placement and instruction order

We wrote this follow-up after examining both 4B mixed RL and MOPD outputs on the new questions. The original experiment was still running, and we had not examined any other new model's answers or aggregate scores. The additional instruction-order generations had not begun. We retain the original scoring rule, its decision and every original response. This is a separate exploratory test on reused questions.

## Why

For the 4B mixed-RL checkpoint, the rewritten Report prompt (B) produced 103 of 900 correct last-line scores at the primary deadline. Yet 822 responses contained a single correct RESULT line somewhere. Both an inability to compute the answer and a failure to put it last can lower the original score. The wording effect cannot be attributed to arithmetic without separating these outcomes.

## Fixed-response audit

For every model and condition, compare these scores at 1,024 and 2,048 tokens. A missing normal stop at the deadline earns zero in every score. Ignore blank lines and trim line edges.

1. Original numeric score on the final line, regardless of format.
2. Exact final line, requiring RESULT, one space and a signed or unsigned integer. This was already a planned sensitivity check.
3. An unambiguous labeled value anywhere. Extract the set of integers on all lines that match rule 2 exactly. Use the value only when the set has one distinct member. Duplicates of that same value count once. Missing or conflicting labels score zero. Select before consulting the answer key.

Compare 2 with 3 to vary location while holding the line syntax constant. Separately count conflicts, exactly one correct labeled line, correct unambiguous labels away from the end, and compliant three-line reports with the correct answer. A correct label elsewhere need not represent a model's intended final answer. Prompt compliance and the original numeric score remain distinct.

## Reordering the instructions

For each mixed-RL and MOPD checkpoint at 4B, 8B and 9B, collect six fresh draws on all 150 new problems with each of two versions of Report B. One repeats the prompt verbatim. The other moves the pair of sentences specifying the RESULT line, including the no-units rule, to the very end of the prompt. Preserve the remaining sentence order. Check that only sentence order changes. The question, tag and word count are fixed. Use disjoint new seeds for the two forms and the same schedule across checkpoints. All other generation settings match the transfer study. This gives 10,800 new responses from the existing six checkpoints.

The main outcome is the change, moved minus original, in the percentage of responses ending with a correct exact RESULT line by 1,024 tokens. The paired change in the percentage containing a correct unambiguous labeled answer anywhere is the comparison. We predict the first change exceeds the second. Report both estimates and their difference, with two-sided 95% percentile intervals from 5,000 resamples of the same 150 problems as in the main protocol. Report raw levels, numeric accuracy, compliance, joint success, timeouts and the longer deadline. Use all attempts. No pooled test treats checkpoints as independent replications. These results cannot rescue, replace or reselect the transfer rule.

The wording comparison identifies an effect of instruction order under these two prompts. It cannot by itself establish the mechanism of instruction following or attribute that effect to any training method.
