# Does one problem separate rewards for rescuing failures and rewarding passes?

This extension is exploratory. We have seen the previous OpenBench results, the four-rule algebra, grade coverage (302 original, 250 reparsed, 191 fully stable rows), and the program-only overlap counts for Opus. We record the following calculations before testing the within-row order control, split-screen yield, or controlled selectors. No model or judge is queried.

## Probe

Use one identical prompt, reference and pair of binary graders for every draw from a starting and an updated policy. The first bit of a reply is M (the program), the second J (the judge). Keep all draws, including both failures. An ungraded draw is missing, never automatically a failure. Never combine wordings as if they were the same prompt.

The estimand for a problem is the change in log odds ratio between the two grades. Given the starting probabilities P, suppose updated probabilities Q multiply each grade cell by an arbitrary factor for the M value, an arbitrary factor for the J value and a positive increasing function of a single reward, then normalize. These quantities can all vary by question. The interaction is negative for max(M,J), positive for M+MJ and zero for M or J alone. This allows nuisance shifts in both grades. A single grader, an additive shift and no change cannot be separated under that freedom. If only one grader has an unrestricted shift, a second contrast is possible with stronger assumptions.

Condition on pooled cell counts and both updated grade margins, separately by question. Use the coefficient product of binomial counts as the exact reference distribution for the updated 11 count. For independent questions sum these counts by convolution. Use an inclusive, doubled smaller tail capped at one. A directional conclusion needs a nondegenerate table and a two-sided probability at most 0.05. An inconclusive result or a violation of the assumptions supports no label. This is one primary test per specified comparison, not a license to search across services.

## Data checks

* Count the availability of all four cells on OpenR1-Math-Raw for both forms of the machine reference. Recover shard and row offsets from the earlier cached columns. Release numbers and grade patterns only. Fully stable means both grade vectors from the program coincide entry by entry and all four cells occur. This screen says nothing about truth or support on a different policy.
* Order control. Using the original grades, take the first floor(k/2) candidates as the earlier group and all others as the later group, for every complete row. Record the exact conditional test above. Recompute with reparsed grades. Candidate order and collection need not be exchangeable. This is a descriptive diagnostic, not a known change in training.
* Split check. For every complete eight-generation row, compare availability using the first four with availability using the last four. Do not use the full-row or stable screen for this check. The halves can be dependent.
* Opus feasibility. Use both original sets of 96 questions, two exact wordings, two draws per release and wording. A necessary condition for an informative comparison is that each policy shows exactly one program pass. Tabulate upper bounds without inventing AI grades. Keep unresolved program grades separate. Do not submit private responses to another service.

## Controlled experiment

Use the 191 stable grade rows as fixed response pools. In each row, the starting selector draws a candidate uniformly. The other selector draws two candidates uniformly with replacement and returns the one with the larger reward, breaking ties fairly. Compare the same selector with itself and with one of four rules (program, judge, rescue, bonus). Enumerate the probability of each informative orientation for a block of two baseline and two selected answers. Calculate the exact distribution of directional counts for independent blocks on every row. Use one and eight blocks per row and the same two-sided, unrandomized 5% fair-sign test. Report eligibility, positive and negative calls and inconclusive outcomes. Blocks are deliberately scored separately for this budget calculation. They give a simple lower-cost computation, without a claim of statistical efficiency. This experiment changes only the selection of replies. It contains no new training.

## Practical interpretation

A real transfer test would freeze the question set independently of the responses used for testing and keep inference settings fixed. The same external grading decisions must represent the hypothesized rewards. A result on a controlled selector may instead be a counterexample to attributing a signal to training. Do not infer any private training recipe from these checks.
