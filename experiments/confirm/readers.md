# Applying other reading rules to the existing replies

This is an exploratory analysis after the [matched study](protocol.md). All original estimates, the failures on the first and transfer panels and the behavioral hypotheses are known. We specify the following extra rules before computing either new extraction series. The comparison does not create a new replication, spend on inference or change earlier tests.

## Which replies?

Use the assigned, adaptive-thinking coding prompts for Opus 4.7, 4.8, 5 and 5.5. Reuse 1,536 original replies and 1,536 matched replies at the 512-token cap, plus the 1,536 replies in all four conditions of the transfer panel. The extra position reversals are outside this analysis. Keep empty, capped and refused replies. Never execute a program or send a reply to another service.

## Fixed extraction rules

Test for a parseable top-level Python function with an argument and a nonempty return expression in its own scope, using the same static [syntax check](../delivery/parse.py) in all cases. Score any qualifying function. The four readers differ in how they choose the text to parse.

1. **Function** and **strict** repeat the existing definitions. Function can isolate a definition in prose or unfinished blocks. Strict requires a complete, parseable block labeled for Python or without a label.
2. **CommonMark** uses [markdown-it-py](https://markdown-it-py.readthedocs.io/en/latest/using.html) 4.4.0 in its CommonMark preset. Consider fenced blocks with a Python label from the original set or no label. Use the first whitespace-delimited word of the info string. Score a reply if any such block parses in full and qualifies. [CommonMark §4.5](https://spec.commonmark.org/0.31.2/#fenced-code-blocks) allows the document or containing block to end an unclosed fence.
3. **Last pair** independently implements the default extraction branch of [LiveCodeBench's code-generation utility](https://github.com/LiveCodeBench/LiveCodeBench/blob/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24/lcb_runner/utils/extraction_utils.py#L3-L16). Take the text between the final two lines containing three consecutive backticks regardless of language. Return no candidate if fewer than two lines match. Require the whole candidate to parse and qualify.

These are replays of text-processing rules on our own prompts, not benchmark scores, program tests or evidence about deployed application success. The two new rules use an existing Markdown implementation and a published block-selection rule, respectively. Both still use our Python criterion.

## What to report

For each reader, show the number accepted per release and the signed loss in percentage points for all three updates, plus the change in each loss relative to the function rule. Also report early-marker and cap increases as descriptive indicators. Use the same 20,000-draw, topic-stratified whole-problem bootstrap as the matched study. All intervals for signed contrasts are descriptive 95% intervals. On transfer, retain the separate cap and instruction combinations. Do not interpret post-treatment subsets as new intervention arms.

For a common, unsigned scale on the two 96-problem panels, compute the existing 50 times unbiased squared MMD with the equality kernel for six binary variables. Use the four readers, the first-128-character definition marker and the output limit flag. Under independent samples this targets 100 times the average squared difference in per-prompt event probability. It is distinct from squaring a pooled rate difference. Two draws per endpoint are required, ruling out the transfer panel.

Report every pair of the three adjacent updates in each panel for each variable. For this exploratory set of 36 comparisons use 200,000 draws, seed 22122026, the same strata and linear two-sided percentile limits with tail probability 0.025/36. This adjustment covers this set alone. Report pointwise estimates as well. If an adjusted interval includes zero, leave the ordering unresolved. Do not treat this adjustment as removing selection based on already observed results.

Reproduction will release binary outcomes, hashes, scripts and estimates. No reply text or API identifiers are public. Readers can verify the calculations from indicators. Synthetic checks will illustrate typical differences.
