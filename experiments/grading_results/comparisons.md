# Can a matched comparison isolate a grading rule?

These are **exploratory checks after seeing the labels**, using the existing 12 fits and 11 controls. We noticed two rankings in the observed data. We also inspected ratios of AI-only passes and tried several pool sizes on the DPO Rescue comparisons. No data here constitute a fresh test. The purpose is to find falsifiable predictions for a future replication. None replaces the [blind test](results/summary.csv).

## A matched group with a known composition

Suppose someone supplies three systems matched on learning procedure and seed, one each of Program, Rescue and Bonus. Which member uses each rule? Compare the two kinds of disagreement among all replies. Label the unique maximum of the program-only rate as Program and the unique maximum of the AI-only rate as Rescue. Assign the remaining member Bonus by elimination. Abstain on the group if either maximum ties or they coincide. The exact-recovery margin is the smaller of the two true leaders' advantages over their strongest competitors. Using a known composition and matching information makes this task easier than predicting labels on arbitrary anonymous systems.

Count the four matched training groups, then the three control groups of parent selectors with the same number of proposals. Report both wordings separately, the equal average and all 16 template deletions. Repeat using a more permissive program for evaluation on the same frozen replies. Selectors still return the original answers. Report whether the uniform maximum also holds across both seeds of one procedure, using the minimum rate of the two relevant fits against the maximum of the other four. This stricter check does not match seeds. All decisions use integer counts before rounding.

## A narrower alternative that can be challenged

Could a particular system have obtained its replies by returning one of at most four independent unaltered draws from a **specified** reference policy for each query? The same event must occur in at least one proposal. Thus at every prompt the event probability q under that selector satisfies q ≤ 1 − (1 − p)^4 ≤ 4p where p is its probability under the reference. This is a test of a particular serving alternative. A different reference, different proposal distribution, more proposals or editing can evade it. Failure to reject cannot establish that a selector exists.

Let X and Y count an event in independent samples from the reference and target, respectively, with matching sampling depths for each fixed prompt. For a fixed t between zero and one, the expectation of (1−t)^X (1+t/4)^Y is at most exp[t sum(q/4−p)] ≤ 1 under this necessary condition. This uses independent draws conditional on fixed policies and prompts, allowing unequal rates across prompts. Averaging over a uniform t preserves the bound. The resulting nonnegative statistic E satisfies P(E ≥ c) ≤ 1/c under the stated null for a fixed test. Expanding the second factor and integrating term by term gives the formula used in the code.

Use the actual maximum selection budget of four as a reference point. Report all four grade cells for both wordings and both checker definitions, on all eight matched Program-to-hybrid contrasts and all 23 comparisons from the original parent to a trained model or control. That makes 496 entries, many dependent. A threshold of 496 / 0.05 = 9,920 would control the familywise error for a **prespecified** grid by a union bound. Report this scale only as context. Prior inspection, choice of events, other diagnostics and tuning on these labels preclude a new confirmatory claim. All results concern sampling fluctuations of these fixed policies, never the variance across training runs.

The method also gives a useful counterexample. In an ideal population model that exactly multiplies parent probabilities by four to the reward power at each prompt, switching from Program to Rescue multiplies the AI-only cell by four before renormalization. Switching from Program to Bonus halves the program-only cell. A service with the same Program distribution, the two graders and a known cell mass can exactly implement these two laws by randomized selection from at most four or two proposals respectively. This is an identity for an idealized tilt. It does not assume that empirical SFT or DPO adjusts new prompts this way.

## Results

| Three systems compared | Program lead (pp) | Rescue lead (pp) | Correct groups over the 16 template deletions |
|---|---:|---:|---:|
| SFT, seed 1 | +0.23 | +1.33 | 15 |
| SFT, seed 2 | +0.62 | +0.98 | 16 |
| DPO, seed 1 | +0.13 | +5.50 | 12 |
| DPO, seed 2 | +0.65 | +7.39 | 16 |
| Selection from 2 | +0.13 | +5.37 | 16 |
| Selection from 3 | +0.46 | +8.24 | 16 |
| Selection from 4 | +0.85 | +10.94 | 16 |

Each lead is the true rule's share minus its strongest rival's share in percentage points, weighting wordings equally. The Program column uses program-only passes. The Rescue column uses AI-only passes. [All 918 comparisons](results/matched_ranks.csv) include both checkers, both wordings and their mean, each template deletion and the stricter separation across seeds. Entries are dependent.

The rule matched all 4/4 training groups and all 3/3 selection groups on the average. On the original wording alone it matched 3/4 training groups. On the alternate wording alone it matched 1/4, made two errors and abstained once. The stricter across-seed condition failed in both procedures. Under the relaxed program the equal average gave 2/4 training groups. The pattern can reveal a relative preference in this constructed setting, without identifying the stage where that preference was applied.

**Bounded selection.** On the first wording the second DPO Program and Rescue fits produced 5 and 180 AI-only passes in 1,536 draws each. This gives E = 13,648,975,849, the only value above the reference scale of 9,920 in the [496 comparisons](results/selection_grid.csv). For the first DPO seed the counts were 7 and 108, giving E = 2,249. Both rewordings gave E below one. With a relaxed checker the largest value anywhere was 3.33. No contrast using the untuned parent reached the reference scale. The necessary condition is hard to reconcile with the largest contrast if proposals come specifically from the matching Program fit. This cannot rule out other training or serving changes.

Run `python -m experiments.grading_results.comparisons` for both tables. The [tests](../../tests/test_grading_retrospective.py) verify the ranking and exact distribution identity on all 165 grade compositions of eight candidate slots, and check the selection formula against direct integration of small polynomials.
