# Can we distinguish ways of grading a model?

This study asks which changes in an output distribution could follow from allowing an AI judge to change a program's decision. We measured a public grading archive and replayed a separate checker on fixed Opus replies. We also calculated the behavior of explicitly defined answer selectors. The four-policy Qwen experiment is prospective. We have no verified grader labels for Opus.

## Observed comparisons

**A change among accepted replies.** If a service draws from a common population of replies and gives *every* program pass the same multiplier, the conditional distribution within the passes must stay fixed. This allows an arbitrary second grader to rescore failures and different multipliers across prompts and services. It is a restriction on output selection. Ordinary training need not satisfy it.

Pair the two releases on identical user messages and draw indices. Take the first pairing per problem on which both pass, before examining the box marker. Count a box if the reply includes a literal `\boxed{`. The comparison is [exploratory](invariance_plan.md).

| Earlier to later | Set | Both passed | Earlier alone used a box | Later alone used a box | Adjusted sign probability |
|---|---|---:|---:|---:|---:|
| 4.7 to 4.8 | Initial | 83 | 1 | 44 | <0.0001 |
| 4.7 to 4.8 | Matched | 84 | 0 | 55 | <0.0001 |
| 4.8 to 5 | Initial | 72 | 30 | 3 | 0.00013 |
| 4.8 to 5 | Matched | 77 | 26 | 5 | 0.01768 |

The exact sign calculation conditions on discordance. Its reference distribution assumes fair switch direction within each prompt, independent across selected problems. Bonferroni adjustment covers [92 tests](results/invariance.csv) across release steps, setting changes, repeated draws, two features and two grades. Four cross-release comparisons pass the 5% threshold. No repeat-draw comparison does. The box feature was selected after reading summary counts. If only [batches](results/batches.csv) give independent directions, the two sets contain one and three untied batch votes for 4.8 over 5. The evidence then does not resolve the question. Neither comparison identifies a training algorithm or establishes a change in the use of AI graders.

**What if we pick a different pair?** An additional [exploratory check](results/matching.csv) gives sharp descriptive bounds. For each qualifying problem choose exactly one pair passing the program. Keep the same wording, and either match draw indices or allow any two draws. Minimize or maximize the net earlier-only count independently within each problem. For 4.8 minus 5, matching draw indices gives ranges of 13 to 45 and 2 to 43. With arbitrary draw pairing the latter range includes zero. These are possible selections on observed replies. They are not sampling intervals or tests.

**Why the multiplier matters.** Consider equally frequent short and long passes and an intermediate-length failure. Draw twice independently. Choose a highest-graded reply and favor brevity for ties. Among original passes the odds of a short reply versus a long one are 5∶3 before rescue and 5∶1 afterward. A length-dependent tie breaker violates the equal-multiplier restriction even though only failures change grades. The [nine ordered pairs](matching.py) give this counterexample by enumeration.

**A change in the measurement.** Our [replay](archive_plan.md) uses the published [extraction code](https://github.com/hkust-nlp/RL-Verifier-Robustness/blob/f2460fffa9f1526eae580c8b54027c5b9da30408/verl/utils/reward_score/hf_math_verify.py#L106) and [routing rule](https://github.com/hkust-nlp/RL-Verifier-Robustness/blob/f2460fffa9f1526eae580c8b54027c5b9da30408/verl/workers/reward_manager/genRM.py#L268). One numeric key is `19`. A stress test uses `\boxed{19}` instead. Both reach Math-Verify as the same expression. A failed nonempty answer can be referred unless both the raw key and extracted value parse as numbers. The wrapper therefore changes eligibility on its own. Only 28 of 40,315 [released training keys](key_formats.csv) contained a box. No AI grader was called on the private replies.

| Probability of referral, Opus 5 minus 4.8 in percentage points | Plain key | Boxed key | Change in gap |
|---|---:|---:|---:|
| Initial 96 problems | −1.82 [−7.03, 2.86] | 17.71 [8.07, 27.08] | 19.53 [10.68, 28.13] |
| Matched 96 problems | −2.08 [−8.59, 4.17] | 13.80 [2.60, 24.74] | 15.89 [6.77, 25.00] |

The [intervals](results/contrasts.csv) are paired percentile bootstrap sensitivity estimates with 50,000 resamples within four topics, using Bonferroni tails for six displayed comparisons and nominal 95% joint coverage. Each set gives 384 replies per release, including cap hits. Both plain-key intervals span zero. Other release comparisons were not used in these intervals.

Six ordinary conditions on the first set and four on the second give [3,840 replies](results/routing.csv). Wrapping raised referrals from 140 to 972 while preserving all program decisions. Among 1,920 [pairs of draws](results/opportunity.csv) on an exact message and release, at least one answer became eligible for review in 635 pairs with the boxed key, versus 97 with the plain key. A referral is only an opportunity. The [192 additional setting-control replies](../shift/) are separate. Ten ordinary comparisons and one control hit a guard for unresolved math. They are scored as failures in the counts, omitted in within-grade tests and covered by [sensitivity bounds](results/sensitivity.csv). All 832 changes involve resolved numeric candidates.

[Reference arithmetic](answers.py) and [keys](results/answers.csv) define the exercise. A pass measures the checker's output, which can disagree with mathematical correctness. The [number search](readout_plan.md) uses decimal token matches on 190 problems. We added a rule after inspecting patterns. Read the last number-bearing simple box, otherwise the last number-bearing bold span, and require one number. [All five searches](results/mentions.csv) include incidental-match controls with other keys in the topic. They do not adjudicate solutions. The two panels both have prior analyses.

## Which answer pairs separate the graders?

We tabulated [OpenR1-Math-Raw](https://huggingface.co/datasets/open-r1/OpenR1-Math-Raw/tree/8d393c2b3e26e522ba5a9f57ded43211a55e65c7), generated from NuminaMath 1.5 with DeepSeek R1. The archive provides [Math-Verify and Llama 3.3 70B Instruct grades](https://huggingface.co/datasets/open-r1/OpenR1-Math-Raw#dataset-description). These are evaluation decisions, with no assertion about DeepSeek's private training rewards. See the [selection plan](selection.md) and [exploratory extensions](design_followup.md).

* Of 516,499 rows with 1,209,403 answers, 420,305 rows have exactly two answers. All three grade vectors are complete on 294,551 of them. The other 125,754 lack both program grades. The [coverage totals](results/coverage.csv) reproduce the dataset card. One source supplies 248,753 complete pairs.
* On the [complete pairs](results/pairs.csv), the program and Llama disagree on 225,140 of 589,102 individual grades. They choose opposite winners on 2,338 pairs, 0.79% of all complete pairs or 32.91% of the 7,105 pairs on which both choose a winner. The largest class of changed rankings consists of 99,233 ties under the program with a strict AI preference. Re-extracting the reference using Llama changes the opposite-winner rate to 0.36%. Allowing any values for missing program grades gives [0.56–10.10%](results/missing.csv) across all two-answer rows.
* [Order](results/order.csv) keeps draw positions. [Strata](results/strata.csv) orders candidates by their two grades. In a code `01`, the first bit is the program and the second is the AI grade. The [source average](results/macro.csv) weights the eight sources equally. A tie includes either two failures or two passes.

## Two idealized experiments

1. **Select one candidate.** Choose uniformly among the maximizers of the program, AI or their disjunction. This last version accepts every AI-approved failure, unlike the restricted checker above. For a fixed pair, adding approvals only moves probability toward newly accepted answers. This is true even if the program initially rejected everything. The difference in [selected AI-only share](results/sampling.csv) thus equals the [average total variation](results/separation.csv), 7.89 points on the complete two-answer rows. The best equal-prior decision on one selection reaches 53.94%. This result assumes the two named selection rules on the same fixed pool.
2. **Observe switching direction.** Compare two independent choices, one per checkpoint, on the same two options. Suppose the new relative odds equal the old odds times `exp(b × reward difference)`. Conditional on a change, the odds of moving toward the AI-preferred option are that multiplier. The starting odds cancel. If service conditions change, the cancellation can fail. Common support is essential. See [DPO, equation 4](https://arxiv.org/abs/2305.18290v3) for one motivation for exponential tilting. This relation alone cannot identify how the change was implemented.

[Transfer](results/transfer.csv) gives exact binomial calculations for the first experiment under independent sampling with replacement. At 96 decisions, a detector using only the selected AI-only count has 88.14% mean accuracy if each source's true rates are known. Using pooled rates from the other seven gives 55.36%. Pairing services can detect the direction of change but is nonspecific. A two-sided 5% sign screen detects a positive change in 88.30% of program versus fallback trials and 89.85% when the substitute is direct AI selection. The remaining trials can include abstentions. The paired setting takes two calls per question. The [first conditional design](results/conditional.csv) uses four strata, a program, direct AI, fallback and a coin.

In the [second conditional design](results/rewards.csv), consider a program pass M and an AI pass J. The four stylized rules are M, J, max(M,J), and M + MJ. The last adds a unit bonus on success, inspired by the judge baseline in [Yoon et al., §5.4](https://arxiv.org/abs/2610.19525v1). Orient pairs so the AI prefers the first answer. On 38,711 double program failures and 60,522 double passes, the rules predict, respectively, preference on neither group, both, failures only and passes only. This omits eligibility restrictions and assumes known external judges. [Exact identification rates](results/switches.csv) use a specified directional probability and equal priors. [Expected cost](results/yield.csv) counts switches separately from calls. These calculations describe no observed model decisions.

## Published training effects and the next experiment

[Printed components](printed.csv) are transcribed from [Aggarwal et al., Tables 4, 7, 8](https://arxiv.org/abs/2603.18886v1) and [Huang et al., Tables 2, 7, 9](https://arxiv.org/abs/2505.22203v3). [Calculated contrasts](results/published.csv) compare graders against each table's program run. For Aggarwal et al. we average components equally within the authors' evaluation groups. The Table 4 GPT-OSS DeepScaleR components average 26.42 on the harder-to-check tasks. The printed average is 27.42. We use 26.42. The eight contrasts have overlapping baselines. Six show a smaller gain on harder-to-check tasks, one a larger gain and one falls within a conservative rounding band of 0.20 points. The other rows report changes in the printed benchmark average.

[Our frozen protocol](protocol.md) compares four Qwen2.5-7B GRPO checkpoints, the base and Instruct references, and three fallback graders. Only the [1,104 fixed program grades](checker.csv), [lexical overlap](exposure.csv), token checks and study design are completed. No new checkpoint outputs enter this release. See [eligibility by form](results/items.csv).

## Reproduce

From the repository root, the first two commands use the public inputs only. The third prints the frozen GPU schedule.

```sh
uv run python -m experiments.graders
uv run python -m experiments.graders --export /tmp/graders-replay
uv run python -m experiments.graders.acquire
```

[Input manifest](archive.json) pins all 39 source shards and the [training file](https://huggingface.co/datasets/hkust-nlp/deepscaler_simplelr/tree/1042175c0b3475e10724e42626de5d79fc8152d9). For OpenR1, we retrieved Parquet metadata and column ranges and independently checked the counts per shard. Full-shard hashes were obtained from the repository manifest. Rebuilding with local full shards verifies these hashes before recomputing [compressed counts](openr1.csv.gz). See the [source license](licenses/Apache-2.0.txt). These are aggregate derivatives of the Open R1 data. No solution text is included.

The optional reconstructions use PyArrow 20.0.0 or Math-Verify 0.7.0 and word2number 1.1 with the [upstream checkout](https://github.com/hkust-nlp/RL-Verifier-Robustness/tree/f2460fffa9f1526eae580c8b54027c5b9da30408). The historical Math-Verify version is unknown. We replay the extraction and mathematical comparison locally with input guards. The last two commands require the original private archives. The public `opus_flags.csv` and `mentions.csv` start after text extraction, allowing independent recalculation of the displayed counts and statistical tests.

```sh
uv run --with pyarrow==20.0.0 python -m experiments.graders.collect --openr1 "$OPENR1" --training "$DEEPSCALER"
uv run --with math-verify==0.7.0 --with word2number==1.1 python -m experiments.graders.checker "$UPSTREAM"
uv run --with math-verify==0.7.0 --with word2number==1.1 python -m experiments.graders.regrade "$RUNS" "$UPSTREAM"
uv run python -m experiments.graders.mentions "$RUNS"
```

The GPU study is separate. With the hardware, pinned model files, vLLM environment and appropriate GPU budget available, `python -m experiments.graders.acquire --run` collects all nine models to `runs/grader-traces-v1`. Run `python -m experiments.graders.acquire --verify` to verify the archives. Use `python -m experiments.graders.policy runs/grader-traces-v1 "$UPSTREAM" --export "$NEW_DIR"` in the local scoring environment to calculate the frozen checks. The offline study never launches this run.
