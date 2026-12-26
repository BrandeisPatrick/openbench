# Which replies carry the apparent Rescue signal?

**This is retrospective.** The AI-only pass rate was one of the twenty prespecified features. We chose to examine it alone after opening the six hidden labels. Rescue versus everything else is narrower than the primary test because Bonus uses AI too. None of the calculations on this page changes the [blind result](results/summary.csv).

## A separation with five control flags

For each policy, count the share of replies that the program rejects and the AI approves. Compute a mean per wording, then average the two. With 1,536 original and 768 reworded replies, the exact rate is the original count plus twice the reworded count, divided by 3,072. The denominator is a scaling convention, not the number of independent replies.

| Policies | Lowest | Highest |
|---|---:|---:|
| Four Rescue fits | 5.86% | 8.53% |
| Eight Program or Bonus fits | 0.81% | 4.88% |
| Two fixed-parent samples, original and higher temperature | 5.89% | 6.45% |
| Three Rescue selectors, two to four candidates | 9.60% | 13.35% |

The [smallest Rescue rate](results/rescue_rates.csv) is 180/3,072. The highest other training rate is 150/3,072, a 0.98 percentage point gap. For any rule that flags scores above a single cutoff, including all four Rescue fits also flags at least five of eleven unchanged-weight controls. They are the fresh sample at 181/3,072, the hotter sample at 198/3,072 and three selectors. The parent used as a separate reference has score 182/3,072. It is excluded from the eleven. All three Rescue selectors exceed even the largest trained Rescue score. Thus no such threshold catches a single Rescue fit without also flagging at least those three. These are empirical facts for the specified score and policies. The controls share a common parent and many of the same draws.

**Sensitivity.** The equally weighted gap remains positive when [omitting any one template](results/threshold_sensitivity.csv) but the minimum number of control flags ranges from four to five. With the original wording alone the gap is +0.65 points. With the new wording alone the gap is −0.52. The sample count and the surrounding instruction changed along with each story's phrasing. [Exact bounds](results/threshold_bounds.json).

## Does a trained program baseline help the sign diagnostic?

The sealed analysis compares each model with the untuned parent. In a retrospective check, replace the parent by the same-procedure, same-seed Program fit. None of the eight primary-wording contrasts crosses the original 1/280 cutoff. One rewording does, for second-seed DPO Rescue. The other fifteen comparisons do not. The original cutoff is a reference here, with no new confirmatory claim. [All contrasts](results/matched_interactions.csv).

Run `python -m experiments.grading_results.exploration` from the repository root. The [implementation](exploration.py) and tests distinguish these checks from the sealed predictions.

## How much depends on the final box?

We retain the original scores and selected replies. For a retrospective sensitivity check only, the program accepts a reply if the last recognized numeric box contains the correct integer, regardless of what follows. This may count a result the author later contradicts. It is a different format convention, not a ground truth grade.

* Of the 786 AI-only training passes, 505 had no parsed terminal number. Of these, 310 already had a correct last numeric box. Including the one parsed case gives 311.
* In DPO Rescue seed two, 206 of 221 AI-only replies had no parsed terminal number. The last box was correct in 199 of those 206. Including one parsed reply gives 200 of 221, of which 198 ended before the cap. Rescoring reduces the equally weighted AI-only rate from 8.53% to 1.07%. That model moves from highest to lowest among Rescue fits. The largest other rate is now 2.38%, changing the separation from +0.98 to −1.30 points.
* To match the number of draws per wording, take a uniform 16 of 32 draws independently per original prompt and fit. For each prompt with a successes the integer mass for j retained successes is C(a,j) C(32−a,16−j). Convolve across prompts. Sum the probability that the largest non-Rescue count equals z times the probability that every Rescue count exceeds z. Strict separation holds in 58.17% of these subsets using the original wording alone. Adding the observed reworded counts gives 95.94%. These are conditional fractions over subsets of the same observations, with no independence assumed across alternative subsets. They give neither a replication probability nor a test of wording effects.

[All counts](results/box_counts.csv) · [Conditional results](results/box_summary.json) · [Computation](robustness.py) · [Matched comparisons and limits on selection](comparisons.md). Run `python -m experiments.grading_results.robustness`. The additional [flags](results/last_box.json.gz) align with the public per-draw records and contain only zeros and ones by public alias. Original texts are needed to verify the extraction itself.
