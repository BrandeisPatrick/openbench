# Which release changes could simple truncation explain?

[Paper](https://github.com/BrandeisPatrick/manuscripts/blob/main/post-training/paper.pdf) · [Design](https://github.com/BrandeisPatrick/openbench/blob/024fa8f1ae70048bb584fee2edf30881f87e2648/experiments/censoring/protocol.md) · [Bounds](results/positions.csv) · [Earlier experiment](../confirm/)

These are new calculations on 7,104 previously collected Opus coding replies. No new calls were made. The distributions describe where the first Python definition marker ended in the visible text. A marker need not be valid Python. The test concerns a very specific hypothesis. Every release can hide a whole reply or erase any suffix, even as a function of the full reply. It cannot rewrite the prefix, retry an answer or change the generation process.

| Opus pair | First 96 problems | Matched 96 | Different 48 | Same 48, code first |
|---|---:|---:|---:|---:|
| 4.7 → 4.8 | 51.0–51.3 | 61.7 | 31.3 | 0 |
| 4.8 → 5 | 26.0–27.9 | 21.9–24.2 | 38.5–39.6 | 0 |
| 5 → 5.5 | 15.4–18.2 | 17.7–20.3 | 25.0–26.0 | 3.1 |

Each entry is the range of total variation distances in percentage points possible for the empirical distributions after assigning every missing marker any position or no marker at all. These are identification ranges, without sampling uncertainty. Single values mean every completion of the missing data gives the same distance. We use a 512-token generation cap. There are 384 replies per release on each 96-problem panel and 96 per release and condition for the other 48. The matched panel uses the assigned placement. The transfer panel changes prompts, placement and number of draws. With code first the 4.8 and 5 distributions coincide because both hit the ceiling. All 96 answers for each had a marker within the first 128 characters.

## Method

Four bins end at character 128, 256, 512 or later, in the trimmed visible string. The indicator counts through the first matching opening parenthesis. A continuation cannot move an already complete match. We leave even normal completions without a marker unclassified. We do not use recorded normalized text lengths to infer marker position in the original string.

Let p and q be the observed subdistributions of the two releases, each divided by **all** replies. Sum the larger of the two rates in each bin and subtract one, flooring at zero. That is the smallest attainable distance. For the largest distance subtract the sum of the smaller rates from one. We verify both by explicit completions. No pairing of random draws is assumed. This test mixes prompts before comparing releases. Per-prompt differences can cancel.

A nonzero empirical lower endpoint can arise by chance. In the matched data, the largest such value from comparing two draws of a single release is 10.4 points. The conditional simultaneous lower limits from the [design](protocol.md) are 44.0, 7.3 and 3.0 points on the three primary comparisons. With the wider correction over all 57 contrasts these fall to 38.9, 3.4 and 0. These calculations require independent problem clusters. They are exploratory, and cannot account for our earlier inspection of markers, dependence across similar prompts or changes to the service. The test gives no label for an objective or a training strategy.

## Reproduce

```sh
uv run python -m experiments.censoring
uv run python -m pytest -q tests/test_censoring.py
```

Use `--export` with a new or empty directory for fresh tables. Inputs are the numerical rows of [discovery](../delivery/results/discovery_items.csv), [matched](../confirm/results/replies.csv) and [transfer](../delivery/results/heldout_items.csv). The [parser](../delivery/parse.py) supplies the existing marker flags. The [first study](../shift/design.py) used disabled thinking for 4.5 and adaptive thinking for later main conditions. The 4.5 to 4.6 comparison thus changes a setting too.

* [positions.csv](results/positions.csv) gives the four position counts, unknown counts, minimum and maximum number of differences, sharp endpoints, signed early-marker range (A minus B) and attaining completions. In a completion the last bin means the definition never appears. All distance and sensitivity columns are in percentage points.
* [fence.csv](results/fence.csv) splits each visible bin by starting a Markdown fence, no first and yes second. This sensitivity measure uses eight bins.
* [events.csv](results/events.csv) has 14 nontrivial subsets per comparison with one-based bin labels. Each signed count is the number in A inside the event plus the number in B outside it, minus the full denominator. The score column evaluates the mixture at zero difference.

Rows marked `draw` compare draws within a release. Rows marked `opposite` use the alternate placement of the same prompts. A model suffix `d` denotes the extra disabled setting. The prompts, releases and draws are reused across checks. Counting comparisons as independent experiments would overstate the evidence.

## How do the results change when matching within prompts?

The [follow-up design](https://github.com/BrandeisPatrick/openbench/blob/ecbda4c7acb9de02e9b3d25eedef915a83a3e4a1/experiments/censoring/conditioning.md) adds two post hoc checks. The published pooled bounds and inversion are unchanged.

* [within.csv](results/within.csv) compares observed histograms within each problem and wording first. For the matched Opus 4.8 and 5 comparison, the lowest mismatch count grows from 84/384 to 195/384. Pairing at the level of the problem and wording prevents cancellation across prompts. It also amplifies sampling noise. The two draws of 4.8 disagree on 72/192 prompts. The stratified mismatch counts have no correction for this noise.
* [agreement.csv](results/agreement.csv) uses all 15 comparisons with two draws per condition and identical prompts. For each prompt average the two indicators of within-condition agreement, then subtract the average of the four cross-condition indicators. Minimize and maximize across every way of completing the missing markers, then average across prompts. On the matched 4.8 to 5 comparison the score times 100 is 22.27 to 24.87. This is a different statistic from a percentage of mismatched responses. A single draw per condition on the 48-problem test does not permit this comparison.

Under independent draws within each prompt, the expected uncensored statistic is half the squared Euclidean distance between the two distributions on that prompt. This is at most their total variation. Minimizing over unknown outcomes can only lower its expectation. The product calculation uses the lower endpoint and the score range from −0.5 to 1, averaging over both instructions for each problem. The last columns use three primary or all fifteen two-draw contrasts respectively. They are conditional on independent problem clusters, separate from the pooled analysis, and exploratory. No new inference calls were used.
