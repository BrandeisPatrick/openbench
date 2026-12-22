# Did Opus change more at the move from 4.8 to 5?

**The largest observed change in response openings came one update earlier.** We asked each release to solve, code and rewrite the same 96 situations. We used 1,152 requests per release and 576 extra requests to check the thinking setting. This study observes visible text. It cannot distinguish a post-training change from an architecture, pretraining, decoding or service change.

| Adjacent releases | Task-specific change J | Pointwise 95% interval | Same-prompt distance |
|---|---:|---:|---:|
| 4.5 → 4.6 | 4.48 | 3.72 to 5.26 | 28.24 |
| 4.6 → 4.7 | 5.25 | 4.36 to 6.17 | 35.04 |
| 4.7 → 4.8 | 9.53 | 8.29 to 10.80 | 37.15 |
| 4.8 → 5 | 3.36 | 2.82 to 3.93 | 21.45 |
| 5 → 5.5 | 3.64 | 3.08 to 4.22 | 22.51 |

Both measures use up to 128 opening characters. J measures whether the *task differences* in a model update align across two specifications. The [baseline](baseline.md) compares responses to exactly the same prompt without task centering. The scales differ. Opus 4.5 ran with thinking disabled. The later five used adaptive thinking. All main settings used low effort and a cap of 512 output tokens.

The [frozen test](https://github.com/BrandeisPatrick/openbench/blob/6d4883b469c963e2faba8467cdf6ed081b20da55/experiments/shift/protocol.md) selected 4.8 → 5 before any completion. Its excess over the two neighboring steps was −3.23 (95% interval −4.04 to −2.37). All four adjusted checks failed the positive-change requirement. The comparison with 4.7 → 4.8 was −6.17 (adjusted interval −7.92 to −4.37). The difference from 5 → 5.5 was inconclusive. The maximum among five observed changes is descriptive. We did not move the target to the observed maximum.

The signed repeatability contrast moved by −27.01 (−32.77 to −21.46). Relative repetition in rewriting dipped at 5 and rose again at 5.5. On 24 matched situations the adaptive and disabled 4.8 → 5 changes aligned positively. That check does not include the adjacent releases. A separate [code extraction analysis](../delivery/) reuses the coding replies.

## Reproduce without paid calls

From the repository root with the development dependencies, run the following checks.

```sh
uv run python -m experiments.shift.calibrate
uv run python -m experiments.shift.release
uv run python -m experiments.shift.reference
uv run python -m experiments.delivery.assess
```

- [Open controls](results/open_windows.csv) use disjoint draws in two schedules per pair. A single switch between parent and student gave +0.35 [0.16, 0.53] across three sizes. Switching at every step and rerunning identical weights gave intervals containing zero. Changing just the scale of a merge gave +0.99 [0.69, 1.30]. [Case scores](results/open_items.csv.gz) and [hashes](results/open_inputs.json) trace back to the two open acquisitions. `test` and `repeat` share situations. Their estimates are not independent.
- [Intervals](results/opus_intervals.csv) read [situation scores](results/opus_items.csv.gz). `k=4` marks the four simultaneous checks. Other intervals are pointwise. `omit1` through `omit4` are leave-one-topic-out estimates. `all96` is the primary set. `matched24` uses the same 24 situations in all eight configurations. `48d` and `5d` denote disabled thinking.
- [Observed totals](results/opus_observed.csv) sum [response indicators](results/opus_features.csv.gz) by task and specification. Columns describe visible characters, exact markers, stops and tokens. `number` credits a numeric occurrence of the scalar answer wherever it appears, which may include intermediate or copied numbers. This is not an accuracy measure. See [supplementary choices](checks.md) and the [calculation key](markers.py).
- [Decision and cost](results/opus_decision.json) and [provenance](results/opus_inputs.json) include request schedule hashes, usage at [Batch rates](https://platform.claude.com/docs/en/about-claude/pricing) and controls. All 7,488 calls succeeded at the API level. Seven 5 replies ended in refusal with empty visible text, retained as empty strings. Every capped response provided at least 128 characters. Every situation had at least one cap across the four-release window, so a complete-case estimate excluding all caps is unavailable.
- [Reference sensitivity](results/reference_sensitivity.csv) is a separate post hoc decomposition of the [open replication](../replication/) at four draws and all available forms. It uses actual teacher responses through public similarities. The allocation and analysis of the Opus comparison use none. For a fixed teacher, the comparator-minus-student difference in squared maximum mean discrepancy (times 100) equals twice the student-minus-comparator difference in cross-similarity plus the comparator-minus-student difference in within-model repetition. The teacher's own repetition cancels. The effect reverses across scores. These comparisons do not implement or validate published distillation detectors.

## Acquisition record

`python -m experiments.shift.design` previews the exact schedule offline. We used ant 2.9.0 and its active profile on December 22, 2026 UTC. The 384 pilot requests form part of the 7,488 observations. We checked transport, input counts, available text and costs before sending the other 7,104. Both phases completed. At posted rates the cost was $20.98. Public files contain numerical measures and public prompts. Raw replies, provider job IDs and credentials are excluded. Independent checks recomputed the main contrasts and bootstrap intervals directly from the local answers using a separate implementation based on differences between pairs of tasks.

Only for a new, authorized, paid replication, configure an ant profile and check current prices and model availability first. `python -m experiments.shift.batch --submit pilot` places an order. Use `--collect pilot` on the same module to retrieve status and then results. Once successful, repeat with `rest`. The runner records an intent before submission. Investigate any uncertain order at the provider before taking another action. Do not resubmit completed IDs. Outputs are private under `runs/shift-v1`.

With the corresponding private runs, the `--export` option on `experiments.shift.calibrate` and `experiments.shift.release` rebuilds the numerical records. Use `--out` with a scratch folder for a separate check. Public users can recompute all statistical decisions from the supplied summaries. They cannot audit raw text extraction without the underlying outputs.

## Supplementary checks after review

[Opening length](results/length_sensitivity.csv) recomputes the task comparison using the first 32, 64 and 128 normalized characters. Shorter strings are trimmed again after taking the prefix, and longer responses are never extended. In the full set the middle-step excess is −3.40, −3.22 and −3.23, respectively. Under `complete` every reply across the four releases, three tasks, two specifications and two draws has reached the window. Only 13 situations meet that condition at 128 characters and the excess there is −0.17. Selection depends on the responses and changes the population. For `complete_code` all 16 coding replies per situation must reach the window. At 128 characters 64 situations qualify.

The [paired checks](results/paired_checks.csv) show how the pooled difference between two open switches depends on model size. Mean to Sum exceeds parent to student by 0.64 points [0.30, 0.99] on New. Leaving 4B out gives 0.08 [−0.20, 0.36]. The same file separates repeat agreement by task. The rebound in C at 5.5 mainly reflects lower repeatability on solving and programming. The [marker counts](results/marker_checks.csv) condition early numbers on reply length and rewrite headings on whether a title was requested. These are post hoc checks. Run `uv run python -m experiments.shift.windows` for offline reproduction.

## Does the coding comparison depend on instruction placement?

[Exploratory splits](results/placement.csv) use the original 96 problems, both draws, the 128-character window and adaptive thinking. The first two columns give the location of each instruction relative to its problem. Each of the four groups has six problems per topic. We resample whole problems within topic for pointwise 95% intervals.

The three-task excess stays negative in every group. The coding-only distance for 4.7 to 4.8 exceeds that for 4.8 to 5 by 12.85 units overall. Among the 24 problems matching the later study's placement (before, after), the difference is −2.78 [−8.03, 2.47]. The corresponding loss of extractable functions is 13.54 percentage points [6.25, 21.88]. Each placement group has different problems. The comparison cannot isolate a causal effect of placement.

For the earlier minus selected difference in scaled squared MMD, the 4.8 within-release term cancels. Half the difference in coding repeatability at 4.7 and 5 gives the within-release term, 7.01. The remainder, 5.85, is the change in cross-release similarity, with the scale and sign inherited from the distance formula. The terms use unrounded values.

Run `uv run python -m experiments.shift.placement` to verify the table offline. Add `--write` to regenerate it from the [public case scores](results/opus_items.csv.gz), [positions](results/opus_inputs.json) and [function indicators](../delivery/results/discovery_items.csv). The original protocol and decisions remain unchanged.
