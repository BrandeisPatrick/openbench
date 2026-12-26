# When can an AI grade change training?

This descriptive calculation follows the [training-input check](exposure.md). It was added during fitting, before observing the bank or any blind predictions. It adds no model, draw or decision criterion. It concerns training inputs in this offline setup.

Use 00, 01, 10, 11 for program and AI verdicts, in that order. For weighted SFT, compare normalized weights. For DPO, compare sets of strictly ordered pairs of individual candidate slots. Count a change relative to Program.

| Switching rule | Necessary and sufficient for a changed input on a question |
|---|---|
| Rescue under either learner | At least one 01 and at least one other type |
| Bonus under weighted SFT | At least one 10 and at least one other type |
| Bonus under DPO | At least one 10 and at least one 11 |

**Derivation.** Weighted SFT is unchanged exactly when the reward difference is constant across the question. Rescue adds one only on 01. Bonus removes half only on 10. For DPO, Rescue makes 01 beat 00 and tie both program passes. With any other type present at least one ordered pair changes. Bonus leaves all program passes above all failures. Its only possible new preference ranks 11 above 10. Changes in labels, gradients, trained policies and test replies are distinct. The result characterizes labels entering the specified losses.

**Candidate count.** Draw a uniform subset of k of the eight observed candidate slots without replacement. This includes duplicate replies as distinct positions, as in the actual update. Write C(x,k) for a binomial coefficient, using zero for x less than k. For a cell containing a out of n slots, a mixture of that cell and any other occurs with probability

```
1 − [C(a,k) + C(n−a,k)] / C(n,k).
```

For disjoint cells of sizes a and b, the probability both appear is

```
1 − [C(n−a,k) + C(n−b,k) − C(n−a−b,k)] / C(n,k).
```

Sum over 512 questions for the expected number with a changed input. At k=8 this must equal a direct comparison of the actual weights and preferences. At smaller sizes the values are exact averages over subsets of observed answers. They do not predict what a newly trained model will do.

[Computation](opportunities.py) · [Exhaustive test](../../tests/test_grading_opportunities.py). For all 165 possible cell compositions of eight candidates, the test considers all 247 subsets of sizes two to eight. It compares the formulas with explicit reward differences and ordered pairs on 40,755 cases.
