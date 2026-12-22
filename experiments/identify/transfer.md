# A different math benchmark and a smaller measurement budget

This is a post hoc stress test of the companion finding. We already know that removing both AIME suites reduced the 16K score from 36 to 19 out of 36. We also know the MATH-500 levels reported in [Li et al., Appendix C.7](https://arxiv.org/html/2609.35347v1). We have not computed the new switch predictions on those records. There are no fresh training runs.

## Does the result extend to another mathematics benchmark?

The DN-MOPD release includes MATH-500, separate from the six-suite outcome. The only available checkpoints are the initial model, a student trained with the math specialist, and the ordinary and normalized multi-teacher students at seed 42. There are 500 items with 16 samples each for all four roles, three sizes and both caps. Use **accuracy only** because the files lack length data. Fit on the third size and classify unchanged, unit to adaptive or adaptive to unit on the other two sizes. For each of the three size pairs and each cap, retain the four seed-42 endpoint combinations. Average the two AIME suite means equally when using AIME.

Compare labels obtained without a reference, with the corresponding initial checkpoint and with the math-only student. Run the three comparisons on MATH-500, on AIME, and with a new benchmark at prediction time only. Use the score difference in percentage points with no recalibration. Fit at 16K for tests at 16K and likewise at 8K. For the MATH-500 test, resample its 500 questions with replacement 2,000 times, using common indices across models and caps (a new random stream). Pair those resamples with the earlier six-suite question resamples. This tests transfer between two math evaluations, not generalization to new training methods.

## What could 150 questions support?

Keep the full six-suite reference directions from the third size fixed at 16K. Remeasure only the other two sizes with 25 questions per suite, sampled without replacement. Share the question sample across every model. Use the same question and draw selections as the [earlier simulation](followup.md) for the six target roles and the initial models. Draw samples for the annealed companion from a separate stream on the same questions. For accuracy use one, two, four or six draws without replacement per question, and also all recorded draws. At all draws include a combined comparison that uses the per-question mean output length too. These means cannot support a length simulation at fewer draws.

Repeat 2,000 times at 16K. Score the 36 weighting contrasts using the three options of no reference, initial model and annealed companion. Report class recalls, average performance and the central range over repetitions. These simulations are conditional on the observed models and samples. A six-suite, 150-question exercise with multiple model accesses is not a cost forecast for a private API.
