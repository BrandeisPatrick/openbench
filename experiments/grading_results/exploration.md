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
