# Can we infer the reward for a wrong answer?

[Paper](https://github.com/BrandeisPatrick/manuscripts/blob/main/post-training/paper.pdf) · [Observations](results/observations.csv) · [Reconstruction](results/synthetic_replay.csv) · [Independent source](results/replication.csv)

The first study uses the published outcomes of [Mohamadi, Wang and Li](https://arxiv.org/abs/2511.11500v3). The second uses the reported sweeps of [Jha et al.](https://arxiv.org/abs/2601.20126v1). The authors of those studies performed all training and evaluation. We computed new diagnostics from their published numbers. We do not distribute or infer the identities of their original responses.

## Main comparisons

A correct answer earns 1, an abstention 0 and a wrong answer costs λ. Other training terms and prompt conditions can vary. Using correct C and wrong W as percentages of all responses gives expected score C − λW per 100 attempts. An operating point is one policy evaluated under one condition.

| Evaluation | Ordered by more abstention | Correct unique price from utility | Minimum average error of a compatible probability score |
|---|---:|---:|---:|
| MATH validation | 10 of 10 pairs | 2 of 5 | 0.477 pp |
| MedMCQA validation | 6 of 6 | 2 of 4 | 0.350 pp |
| MedQA transfer | 6 of 6 | 2 of 4 | 0.910 pp |

The last two evaluations reuse four policies. Pair counts reuse the same policies within each panel. The third column checks prices in the known menu, with zero regret and the option of always abstaining. A price must be the only candidate for that row and match its training label. All three studies above admit fixed potential answers with a series of stricter thresholds on one unobserved score per answer. The error column gives an infimum for these hypothetical scores, averaged over the entire reconstructed population, using the printed C and W point estimates or coverage minus W. On MATH the 2.03% of answers dropped between λ of 1 and 2 alone require a gap of at least 23.48 points on average within that block.

The closest price learned on MATH identifies only 2 of 4 MedMCQA policies from their rates and 4 of 5 *deployment cutoffs* on a single MATH model. The latter changes no weights. A correct label alone leaves the source of the change unresolved.

## Order of analysis and input limitations

* We recorded the [first design](https://github.com/BrandeisPatrick/openbench/blob/eb8b2cb07cb59e6f430723151ca2ca689bc2bcfd/experiments/penalty/protocol.md) after reading the qualitative results. Table 4 gives the MATH runs. These used a shared warm-up and evaluation-based selection. Table 10 reports only the four sampled medical settings 0, 1, 2 and 5. The originally planned price 10 lacks a comparable rate row. Cross-study transfer uses the common menu and no imputation. The prompts may mention the penalty. Training can include formatting penalties beyond the three-outcome utility.
* Table 6 varies the threshold on one confidence model. Residual abstention ties the middle pair at the published C/W precision. The separately printed abstention rates distinguish them. For the supplementary logic and greedy MATH rows we fit Figure 1 and Table 5 by least squares. Every row admits an affine line within rounding, although the least-squares line itself misses the cell for two greedy rows. None of the supplementary rates are pooled with the main data.
* After observing monotonicity, we added the [question-level constraints](overlap.md) from Table 11 and the [calibration analysis](sensitivity.md). The file [synthetic.csv](synthetic.csv) contains invented slot counts satisfying the measurements. For each dataset, cohort is the first positive cutoff at which at least eight of sixteen responses on a question are hidden, with the final cohort never qualifying. An entry remains visible at the first `kept_for` settings. Its latent grade is immutable. The stored counts give one construction among many. They include no source answers, question IDs or learned predictor. Replay tests all 127,904 slots, 13 outcome rows and 10 question subsets. Matching these summaries need not match the hidden joint data.
* Distinguishing format errors from other wrong answers rules out a literal fixed-slot reconstruction of the full MATH table. At least 13 of 40,608 slots must change and [a construction](results/format_replay.csv) attains that number without changing any other checked statistic. This is an arithmetic bound for matched slots at the displayed precision. It does not identify corresponding draws in independently sampled runs. The independent-pair tail column is a sensitivity calculation. Repeated prompts need not satisfy its independence assumption.
* The [second design](https://github.com/BrandeisPatrick/openbench/blob/0a94084129b382f4394dd5b33af7cb99857701ab/experiments/penalty/replication.md) uses all five reward sweeps in Jha et al., Tables 3–6. They report approximately 100 held-out examples. Eight of 30 rows depart from 100% by more than rounding allows. For ordering use reported abstention, and for the two answer categories use the stated correct and wrong rates with the remainder hidden. Sensitivity columns renormalize the three cells or allow shortfalls and excesses to be assigned to any category plus rounding. The signed shortfall equals 100 minus the sum of the three printed percentages. All rewards are interior. Only λ = 1 is shared with the first study, so no shared-label transfer test with two or more alternatives is possible. Duplicates in Tables 1 and 2 are excluded from the sweeps.

**Input correction.** Table 6 of Jha et al. prints 28.0% correct, 58.0% wrong and 18.0% abstention at reward −0.70, a total of 104.0%. An earlier calculation used the residual 14.0% for both abstention columns. The [row data](results/replication_rows.csv) now retain the printed and residual percentages separately. This adds one row outside the rounding tolerance. The orders, incompatibility minima and bounds stay the same. For the excess, we permit a decrease in any combination of cells from their upper rounding limits until the sum reaches 100%. We use the numerical entries in Table 4 where the accompanying prose describes a monotone trend.

## Reproduce without a model

From the repository root, use Python 3.12 or later.

```sh
python -m experiments.penalty
python -m experiments.penalty --export /tmp/openbench-penalty-fresh
uv run python -m pytest -q tests/test_penalty.py
```

The first command verifies the inputs and all 21 tables with the standard library. The second writes them to a new or empty directory. The tests include an exhaustive comparison against finite populations and a grid check of optimality and calibration. To search for a new example, run `uv run --with highspy==1.12.0 python -m experiments.penalty.search /tmp/another-example.csv`. This optional one-thread search verifies each candidate before writing. An alternative valid solution can differ from the archived one.

## Results guide

All percentages are on a 0–100 scale. Prices and scores use their native units. Blank interval endpoints with `empty=1` indicate that no real price fits. An interval may contain no candidate prices despite being nonempty. In `intervals.csv`, `zero=1` adds the option of universal abstention.

| Files in [results](results/) | Meaning |
|---|---|
| observations, affine, ordering | Source rates, inferred lines, residuals, rank and pair tests |
| transfer, transfer_summary | Nearest reference with squared distance, all common labels and ties |
| intervals, inverse_summary, tuning | Utility constraints, rounding checks, deployment comparisons |
| blocks, filters, finite | Drop sets, exact display checks and a first integer example per panel |
| format_cost | Post hoc MATH utility sensitivity. Count a printed format error as an additional half error. This is a proxy for the extra term in Section 3, not the full training objective. |
| synthetic_replay, format_bounds, format_replay | Stronger construction matching the question subsets, error subtype check |
| calibration | Minimum average absolute calibration error at specified or freely placed thresholds. Supremum is the minimum possible maximum local error in points. Display bounds concern rounding alone. |
| replication, replication_rows, matched, between, shared | Second study, reward mappings, procedure comparisons, supported transfers |

[records.py](records.py), [filters.py](filters.py), [formatting.py](formatting.py), [overlap.py](overlap.py) and [replication.py](replication.py) locate the published inputs. [mass.py](mass.py) computes the smallest fraction incompatible with a nested filter and returns a witness. [calibration.py](calibration.py) and [utility.py](utility.py) implement the calibration and optimality checks. The [Opus application](../censoring/) uses separate bounds for two releases with arbitrary censoring. These are methodological examples. There is no recommendation about care or deployment on patients.
