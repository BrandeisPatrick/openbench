# Can one question distinguish a rescue from a bonus?

**Yes for a restricted change in how replies are selected. The same result can arise without any training.** We compare two ways that a second grader could affect a reward. The test uses repeated answers to the same problem, with no model internals or choice prompts. A signal tests an interaction between grades. Any change in generation, selection or evaluation that creates the same interaction is an alternative explanation.

[Original design](protocol.md) · [Pooling follow-up](pooling.md) · [347 row addresses](addresses.csv) · [Results](results/) · [Paper](https://github.com/BrandeisPatrick/manuscripts/blob/main/post-training/paper.pdf)

## One experiment

Ask both policies the **identical** question repeatedly. Grade every full answer with a fixed program M and a fixed judge J. Store the grade pair, even for two failures. Use independent samples with fixed decoding, a known reference policy and identical grader inputs. Freeze the questions before collecting the test data. Missing grades need a sensitivity analysis. The scorer expects complete counts.

For example, [a store sells packs of seven bulbs](../evidence/routing/scenarios.tsv#L11) and the customer needs 89. Suppose the program requires a boxed 13 and the judge requires a correct explanation. Here are illustrative outcomes under these hypothetical graders.

| M,J | Reply |
|---|---|
| 00 | 12 packs |
| 01 | 12 packs give 84 bulbs and 13 give 91, so buy 13. |
| 10 | `\boxed{13}` |
| 11 | 12 packs give 84 bulbs and 13 give 91, so buy `\boxed{13}`. |

These examples explain the cells. Do not show them to the model or supply an extra instruction to one policy. Answering a multiple-choice prompt would introduce another behavior.

## What is identifiable?

Write `g[m,j]` for a cell's probability after the change divided by its probability before. Assume all four probabilities are positive in both policies. Let `g[m,j] = C a[m] b[j] h(R[m,j])`, with positive factors and a positive, strictly increasing function h. All can vary by question. C normalizes the probabilities. Compute

```text
K = g[0,0] g[1,1] / (g[0,1] g[1,0])
```

Both sides of the fraction contain the same factors C², a[0], a[1], b[0] and b[1]. They cancel.

| Reward R | Values at 00, 01, 10, 11 | K | Expected direction |
|---|---|---|---|
| Program M | 0, 0, 1, 1 | 1 | None |
| Judge J | 0, 1, 0, 1 | 1 | None |
| Rescue max(M,J) | 0, 1, 1, 1 | h(0)/h(1) | Negative log K |
| Bonus M + MJ | 0, 0, 1, 2 | h(2)/h(1) | Positive log K |

This distinction is sharp. Given any K below one, choose h(0) = K and h(1) = 1 for Rescue. Above one, choose h(1) = 1, h(2) = K and any h(0) in (0,1) for Bonus. At one, use either single grader. Divide g by the resulting h. The remaining positive matrix has equal diagonal products, so it factors into one multiplier per row and one per column. If even one cell is structurally absent on common support, any three remaining ratios can be written that way after dividing by **any** proposed reward factor. A zero empirical count alone does not prove a structural zero.

No interaction also fits any separable odds change, including no change. Different mechanisms outside this specified class can yield either sign. Even an additive reward M + J gives K = h(0) h(2) / h(1)², which can take either direction under nonlinear selection. The [earlier four-way result](../cutoffs/) requires stronger shared-scale and offset assumptions.

## Test without estimating small probabilities

For each question condition on the four combined counts n, the number of later replies N, and the numbers of later program and judge passes u and v. Given k later double passes the later counts are z = (N − u − v + k, v − k, u − k, k). The product of two multinomial likelihoods gives conditional probabilities proportional to

```text
K^k × product over cells c of choose(n[c], z[c])
```

with 0 ≤ z ≤ n. Under K = 1, [the scorer](conditional.py) convolves the integer weights over independent questions and doubles the smaller inclusive tail, capped at one. This is an application of [exact conditional inference](https://alanagresti.com/articles/agresti_1992.pdf). A 5% test returns a direction when it rejects. A flat or unavailable comparison is inconclusive. Signs can cancel across questions. A direction is no guarantee that all prompts share one mechanism. This is a single prespecified comparison. Repeated searches and correlated batches would need separate controls.

With two replies per policy, information requires all four cells exactly once and opposing diagonals. The probabilities of a change from disagreements to agreements and the reverse are 4 p01 p10 q00 q11 and 4 p00 p11 q01 q10. Their ratio is K. Conditional on one of the two orientations the first has probability K/(1+K). The null is a fair sign. Six unanimous informative observations would give a two-sided probability of 1/32. Six prompts need not supply six informative observations.

## Run the test

From the repository root with the development dependencies installed, run the following commands offline. The example uses the first and last four replies on [shard 0, row 452](addresses.csv#L3). It compares positions in one model's archive. Its conditional tail probability is 0.5.

```sh
mkdir -p runs
printf '%s\n' 'prompt,pre00,pre01,pre10,pre11,post00,post01,post10,post11' \
  '0:452,1,0,0,3,0,2,1,1' > runs/positions-demo.csv
uv run python -m experiments.probe --score runs/positions-demo.csv
uv run python -m experiments.probe
uv run python -m experiments.probe --export runs/recomputed-probe
```

One row per exact prompt, one named comparison per file. Use distinct IDs for different prompts and keep all draws from the same policy and prompt together. The score is the observed total double passes above the conditional minimum. `max_above_min` is the possible range width. Only complete integer counts enter the test.

## How often is it usable?

We recovered zero-based Parquet shard and row offsets from the archived grade columns of [OpenR1-Math-Raw](https://huggingface.co/datasets/open-r1/OpenR1-Math-Raw/tree/8d393c2b3e26e522ba5a9f57ded43211a55e65c7). The [manifest](../graders/archive.json) gives source hashes. All 39 column summaries match. The main offline check verifies the pinned address file and exact grade multiplicities. To check offsets against complete local shards, optionally export the 191 screened questions into a **local, untracked** file with the following command. The optional step verifies full shard hashes before reading them.

```sh
uv run --with pyarrow==20.0.0 python -m experiments.probe.index \
  --dataset /path/to/OpenR1-Math-Raw --questions runs/screened.jsonl
```

* [Coverage](results/coverage.csv) records 67,659 rows with at least four answers among 516,499 rows. All 67,659 have all three grade vectors. With Math-Verify and Llama, 302 contain all four states. Re-extracting the reference yields 250, with 205 in common. Exactly 191 preserve every program bit and contain all four states. These are selected archive rows, potentially overlapping in content. They do not establish mathematical validity or support under other models. The index contains the union of 347 rows and preserves grade vectors as strings. See the [source license](../graders/licenses/Apache-2.0.txt).
* [Split check](results/split.csv) uses all 9,644 eight-answer rows. Of 16 with all four states in the first half, two have them in the second. With a reparsed key the count is zero of ten. The archived draws can depend on collection and filtering.
* [Order check](results/order.csv) compares the first floor(k/2) candidates with the rest on every complete row with k ≥ 2. The original and reparsed tests have 141 and 107 informative rows respectively. Neither comparison is conclusive. Treat the reference probabilities as descriptive because order need not be exchangeable.
* [Opus bounds](results/opus.csv) give the necessary one-program-pass-per-policy condition on two draws each. Of 381 fully resolved messages for 4.8 versus 5, 25 meet it. Of three unresolved messages only one could qualify. This gives an upper bound of 26 of 384. No AI grades or interaction estimates are available for those replies.

## A controlled counterexample

We kept the 191 empirical pools fixed. The baseline draws an answer uniformly. A selector draws two candidates independently with replacement and returns the higher reward, choosing uniformly at ties. The selected mass of each cell is its starting mass times twice the probability of a lower reward plus the probability of a tie. That is an increasing multiplier on the rewards present. It arises wholly at inference time.

[Exact power](results/selectors.csv) multiplies the probability polynomials over independent blocks. The coefficients count total informative blocks and positive orientations. The calculation uses binary64 arithmetic and checks mass and the first moment. One block per row detects Rescue in 7.16% and Bonus in 0.33% of experiments. At eight blocks the rates rise to 97.19% and 8.72%. These are power calculations for this particular rule and set of pools.

The [follow-up](pooling.md) uses 4,096 simulated experiments per rule. Each experiment has 16 baseline and 16 selected replies per row, 6,112 observed replies in total. Both analyses use the **same draws**. The first tests eight separate groups of two plus two per row. The second uses the entire table per row and conditions only once. The underlying selector draws twice for each selected reply.

| Later selector | Counted event | Separate blocks | Full tables |
|---|---|---:|---:|
| Unchanged | Either sign | 133 | 203 |
| Program | Either sign | 108 | 173 |
| AI judge | Either sign | 123 | 185 |
| Rescue | Negative | 3,975 | 4,096 |
| Bonus | Positive | 392 | 3,001 |

[All directions and inconclusive counts](results/pooling.csv) include three wrong-direction calls for Bonus with separate blocks. The paired increase for Bonus is 63.70 percentage points, with Monte Carlo standard error 0.79 points. Finite simulation frequencies differ from exact probabilities. They measure sampling on fixed, deliberately selected pools only. The gain comes with higher control rejection rates. The full-table test makes either call on 4.2–5.0% of these control experiments. Zero observed misses is not a guarantee.

The [implementation](pooling.py) uses NumPy PCG64, seed 26122601 with a separate index per rule in table order, and batches of 64. It evaluates the conditional probabilities in double precision, checking borderline outcomes with the integer scorer. The [tests](../../tests/test_probe.py) verify all two-plus-two patterns, small allocations of labeled draws, ordered candidate pairs, analytical and simulation probabilities, and scalar versus vectorized laws.

## Does a negative direction identify Rescue?

[No.](results/challenge.csv) We added a challenge after the four-rule study. Give the program and judge one point each, then use the same best-of-two selector. This always values the judge, even on passes. Yet the full test called a negative direction in all 4,096 simulations with this additive reward. That is also the direction predicted by Rescue.

Write x for the number of 00 replies, y for 01 and 10 combined, and n for the pool size. For additive rewards 0, 1 and 2 the three multipliers are x/n, (2x+y)/n and (n+x+y)/n. Hence K = x(n+x+y)/(2x+y)². Subtract the numerator from the denominator to get x(3x+3y−n)+y², strictly positive for x ≥ 1, y ≥ 2 and n ≤ 8. [All 70 possible histograms](results/histograms.csv) therefore have K below one. The two rules need not produce the same magnitude.

In the [191 pools](results/effects.csv), the median K is 0.20 for Rescue, 0.4375 for addition and 1.40 for Bonus. The distances from one help explain the unequal power. As a [sensitivity check](sensitivity.md), the block test can use its entire 5% allowance by randomizing at the first non-rejected count in each tail. Integrating over this extra randomness gives 12.49% positive calls for Bonus. The full-table test remains substantially more sensitive here even with its conservative threshold.

## Does the size of the change identify the selector?

The [known-pool design](magnitude.md) gives the auditor the true distribution of candidates in each pool, independently of the observed data. Let z = n − x − y be the number of double passes. Rescue gives K = x/(n+x). Addition gives x(n+x+y)/(2x+y)². Since n+x > 2x+y, the additive K exceeds the Rescue K. On all 70 small tables the order is Rescue < addition < 1 < Bonus. This is a statement about the population quantities.

For each proposed selector we multiply the conditional weights within each question by its K raised to the feasible later 11 count. Keep every candidate whose two-sided conditional probability exceeds 0.05. A unique call requires one surviving group. Unchanged, program only and judge only form one neutral group under this comparison. When the true law is listed, a wrong unique call requires rejecting it. This gives a 5% upper bound on the probability of such a call in the experiment, with no guarantee conditional on getting a unique answer. Separate tests do not guarantee the inclusion of every compatible rule simultaneously.

The [fresh simulations](results/magnitude.csv) use 1,024 trials for each of seven scenarios. The table shows all six outcomes for the comparisons highlighted in the paper. Every trial uses 191 pools with 16 observed replies per policy per pool.

| True selection | Draws allowed for addition | Rescue | Addition | Neutral | Bonus | Several | None |
|---|---|---:|---:|---:|---:|---:|---:|
| Rescue, two | Two | 973 | 0 | 0 | 0 | 0 | 51 |
| Addition, two | Two | 0 | 975 | 0 | 0 | 0 | 49 |
| Addition, three | Two | 891 | 57 | 0 | 0 | 72 | 4 |
| Rescue, two | Two or three | 266 | 25 | 0 | 0 | 707 | 26 |
| Addition, two | Two or three | 0 | 985 | 0 | 0 | 0 | 39 |
| Addition, three | Two or three | 11 | 57 | 0 | 0 | 952 | 4 |

When three candidate draws are allowed for addition, retain the additive group if either selector fits. This removes most false Rescue calls under the three-draw alternative, largely by allowing ambiguity. In the two-only analysis of three-draw data, a sole addition result still picks the wrong number of draws. These are tests of compatibility with the chosen interaction statistic. They discard information about each grade's overall frequency.

## Keep each question's prediction separate

A total of double passes can hide information. Three-draw addition predicts a larger K than two-draw Rescue in 151 of the 191 pools and a smaller one in 40. A balanced four-cell pool gives K = 1/5 for Rescue, 7/16 for two-draw addition and 37/169 for three-draw addition.

We therefore [specified a conditional likelihood](profile.md) on five interaction patterns. Normalize the conditional law separately for each question and each candidate, then multiply across questions. Exclude a pattern if the mean likelihood of its four rivals divided by its own likelihood is at least 20. Under a true hypothesis the ratio has expectation one conditional on the margins, so Markov's inequality bounds the probability of discarding that hypothesis by 5%. Combine the two additive variants into one group. This is a coverage guarantee for one experiment when the conditional laws and independence assumptions hold. An unmodeled selection rule can invalidate it. All estimates below are simulation counts, conditional on the chosen pools.

The [question-level results](results/profile.csv) reuse the 1,024 experiments per condition. For actual Rescue, unique correct calls rose from 266 to 618. For three-draw addition they fell from 57 to 22. The statistic and acceptance rule both changed. The file also records the result of always taking the maximum, which has no comparable error guarantee.

If the original odds ratio is known independently, we can [use only the later replies](results/selected.csv). For a later sample of N with u program passes, v AI passes and k double passes, the probability conditional on u and v is proportional to

```text
choose(u,k) × choose(N−u,v−k) × [K × OR(P)]^k
```

where OR(P) is the initial odds ratio. On the same 16 post draws per pool, this gives 909 unique correct calls and 115 ambiguous decisions under Rescue. It gives 68 unique correct calls and 956 ambiguous decisions under three-draw addition. A forced maximum instead makes 215 errors for that selector. [The other 111 rows](results/selected.csv) use independent simulation streams and the original program decisions on rows where re-extracting the reference changed at least one grade. They are a different screen within the same archive. No training change was tested.

Both analyses require independently known candidate pools. For the first use the same known-pools schema as above. For the second omit the four pre fields.

```sh
uv run python -m experiments.probe --profile runs/known.csv
uv run python -m experiments.probe --known-odds runs/known-post.csv
```

## If the complete selection laws are known

A stronger observer trusts every grade probability, rules out all additional shifts and knows that one of seven exact laws holds. Maximize the probability of the observed post-change cells. If a rival has at least the likelihood of the true law, each such sample path has true probability at most the geometric mean of its probabilities under the two laws. Sum over paths. Independence turns the sum into a product of per-prompt affinities, each raised to the number of draws. Sum over the six rivals to bound the probability of any wrong maximum.

The [largest bound](results/likelihood.csv) is below 0.000026 with 16 selected draws per pool. This is a mathematical upper bound in a simple, fully specified experiment. It uses no measured accuracy on trained models. [The implementation](likelihood.py) rounds each square root upward to the next multiple of 10⁻¹² and computes the product and union bound with integers before rounding upward for display.

Both stronger analyses take a CSV with the following columns.

```text
prompt,pool00,pool01,pool10,pool11,pre00,pre01,pre10,pre11,post00,post01,post10,post11
```

Use exact counts from an independently known, uniform, four-to-eight candidate pool for each prompt. Do not use the sampled pre counts to estimate these four extra inputs. The likelihood command accepts the same file but uses only the known pool and the post counts. It always returns the maximizers, even when all seven hypotheses are poor.

```sh
uv run python -m experiments.probe --known-pools runs/known.csv
uv run python -m experiments.probe --fully-specified runs/known.csv
```

**Next validation.** Freeze a separate set of questions, use genuinely matched training runs sharing a base and examples, and hold out a model family. Compare against changes in decoding and answer selection with the checkpoint fixed. Reward proxies that disagree with the actual graders, different ancestors or unknown serving changes can defeat attribution. No weight or API call was needed here.
