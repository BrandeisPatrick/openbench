# Do Opus releases change in the same direction as Qwen checkpoints?

On the [initial 96 problems](../replication/situations.tsv), one of 15 signed comparisons has a nominal adjusted interval wholly above zero. It pairs Opus 5 to 5.5 with a change from Qwen3.5 parent to distilled student. The score drops from +0.069 to −0.003 when we remove the leading Markdown heading marks and following whitespace, leaving the words intact. The paired change is −0.071 [−0.113, −0.034]. These are similarity units. Results characterize an exploratory comparison of visible text and do not identify how Opus was trained.

## Scope and order of analysis

We reused [open](../replication/protocol.md) and [Opus](../shift/protocol.md) replies. All previously reported family-specific results were known. The original Opus test asked whether the change at 4.8 to 5 exceeded its two neighbors. It failed. The cross-family analysis here is retrospective and was never preregistered.

Before computing the cross-family inner products, we recorded the 15 directed comparisons, equal size weighting, 128-character measure, resampling scheme and sensitivity checks for wording, prefix features, 64 characters, size, topic, draw halves and thinking mode. After seeing the scores, we compared different problems within topic and placement strata. We then examined heading frequencies and rescored the same output windows after stripping heading markers. Results for this last check are exploratory, including the paired intervals. There was no new inference. The [separate matched 96 and additional 48](../censoring/) are excluded here.

## Data and measure

* Each of 96 problems has three tasks (solve, write code, rewrite) and two specifications. Across families the user prompts and instruction positions agree. Qwen used four draws with thinking off and 64 tokens. Opus used two with 512 tokens, low effort and adaptive thinking except on 4.5. We include capped, short and empty replies. Templates, decoding and limits differ.
* Compare the parent to the 80-update Label student, Label to the 80-update domain-normalized student, and a mean merge to the parent plus the sum of teacher deltas. See [Li et al.](https://arxiv.org/abs/2609.35347v1) and [our merge reconstruction](../replication/models.py). These contrasts respectively include all changes between parent and student, a change in feedback weighting, and a stronger merge without further training. No teacher response is an input to the score.
* Use the [opening features](../evidence/routing/features.py) on the first 128 characters after normalization and trimming. For each wording, subtract the mean across the three tasks from the features averaged over draws. Compute the after-minus-before vector for each change. Dot the two families' vectors for the same task and opposite wordings in both directions. Average over those directions, the three tasks, three feature views, sizes 2B/4B/9B and problems, then multiply by 50 as in the [original score](../shift/measure.py). This signed inner product can change with both direction and magnitude.
* For the marker check remove one to six initial number signs followed by whitespace, together with that whitespace, after truncation. Apply this to all three tasks without refilling the window. Header rates in [rates.csv](results/rates.csv) refer to coding replies only.
* Resample whole problems 20,000 times within four balanced topics, preserving all model and task pairings, with NumPy default_rng seed 22122026. Each view uses percentile endpoints 0.025/15 and 1 − 0.025/15. This Bonferroni adjustment addresses the cells within that view. It does not account for later choice of analyses, possible topic dependence, training seeds or service changes. The controls use pointwise intervals.

## Reproduce

From the repository root, the default command reads public numerical measurements and verifies all six result tables. It needs Python 3.12 and NumPy. Full raw responses remain private.

```sh
uv run python -m experiments.alignment
uv run python -m pytest -q tests/test_alignment.py
```

[Inputs](results/inputs.json) record the source revision and checksums for both archives' existing provenance files. [scores.csv.gz](results/scores.csv.gz) has one row per case, open change and Opus pair. The first three scores average to the primary score. The three task contributions add to it. The prefix, literal and shape views average to it. The two split estimates use the first and last two open draws against the same Opus draws. Energy columns give mean squared norms in the same units. The final six columns compare the open case to each Opus problem in its stratum, in ascending case order. One column reproduces the matched score. [checks.csv](results/checks.csv) includes three disabled-thinking fields with zero placeholders outside the 24 eligible problems. [headings.csv](results/headings.csv) gives counts by case and endpoint.

- [Intervals](results/intervals.csv) include the original, masked, paired masked-minus-original and all sensitivity views.
- [Components](results/components.csv) report size, task, representation, normalized cosine and leave-one-topic-out results.
- [Direct comparisons](results/gaps.csv) ask whether one open comparison scores higher than another on the same Opus change. In this post hoc analysis we subtract the scores within each resample. Intervals use the same adjustment over three pairs of open interventions and five updates, separately for original features, heading removal and a cosine. The latter divides the original score by the geometric mean of the two average squared norms, including all tasks, wordings, sizes and problems with the same factor of 50. These are scores on noisy sample means. They are not calibrated probabilities of a method. For 5 to 5.5, distillation minus stronger merge gives +0.040 [−0.039, +0.118] in the original units.
- [Pairing](results/pairing.csv) compares the matched score with its mean over the other five cases in the same topic and two instruction positions. We shuffle Opus case labels 20,000 times within each of 16 six-case strata using seed 24122026. Two-sided tail areas compare absolute deviations from the permutation expectation, including fixed points, with a plus-one correction. Adjusted values multiply by 15 and cap at one. The authored problems need not be exchangeable. Treat these checks as descriptive.
- [Controls](results/controls.csv) compare the same open intervention across size pairs, disjoint halves within size, two parent draw halves against Opus, and the 24-case thinking subset.
- [Rates](results/rates.csv) give denominators, counts and percentage-point changes before and after each intervention.

Only with the original two private archives, run these commands with a fresh output directory to regenerate the numerical inputs and compare the resulting tables. No inference or model download occurs.

```sh
uv run python -m experiments.alignment.extract runs/ /tmp/openbench-alignment
uv run python -m experiments.alignment --inputs /tmp/openbench-alignment
```

We separately checked the signed calculation against the polarized distance, verified all 1,440 problem-level products by averaging over sizes before centering, and checked all masked estimates and paired differences using sparse vectors and task-pair differences.
