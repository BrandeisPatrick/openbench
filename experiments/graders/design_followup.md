# What if the second grade is used only on failure?

This exploratory extension follows the initial OpenR1 cross-tabulation. We have seen the pair counts, pooled selected-answer rates and the range across sources. All calculations below use the published binary labels as inputs. None measures parameters fitted by an LLM.

## Recovered feature

For each program failure with model approval mark the answer as J-only. Select between two answers by program, AI, or their disjunction (fallback). Break ties uniformly. On every prompt, fallback moves probability mass only toward J-only answers relative to the program. Test the identity between the expected change in J-only share and average total variation even when there are more than two candidates. Reverse the roles for the corresponding program-only feature. Check what happens if we substitute the re-parsed reference for the original. Include uniform selection.

## What is lost with a new question source?

For one unlabeled collection and equally likely program versus fallback selectors, calibrate a binomial likelihood classifier on the other question sources. Use only the observed J-only count. For each source compute the exact proportion classified correctly by this rule at 1, 24, 96 and 384 independent problems with replacement. Report complete rows, equal-source summaries and the result if the source rates were known. Compare with two matched services on identical questions, one per selector, by the sign of the paired change. Count a tie as half a hit. Check the false detection rate on identical programs with a two-sided conditional sign test, reporting abstention. Repeat at half strength (mix the selector and a fair coin equally). These are expected decisions in a specified sampling experiment.

## Conditional probe design

Among the six possible distinct-grade pairs use the four with exactly one strict grader. For each of two graders hold the other fixed at two failures or at two passes. Compare the resulting four patterns for a program, direct AI, program plus fallback and a fair coin. Check the contrast matrix rank and the aliases after removing the rows where the program passes both. Derive an exact success probability for an idealized binary comparison at different choice strengths. Include a design that only uses opposite winners, a particularly bad test of supplementary grading against a fair coin. These are diagnostics of assumptions that can fail when data, likelihoods or serving behavior differ.

Forced decisions presume that one of the named rules generated the sample. Check how a change of input population and a change to a reference answer can yield an apparent signal. No model family labels or Opus attribution decisions follow from a result on these selectors.
