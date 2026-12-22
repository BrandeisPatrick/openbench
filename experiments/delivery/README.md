# Did the reply include a Python function?

In the [six-release comparison](../shift/) we noticed that the number of closed Markdown code blocks dropped sharply. Closure alone can conceal a function which is complete inside a reply cut off during a later example. We therefore parsed the visible text without executing any generated code.

| Opus | Started with a code fence | Reached cap | Closed fenced block | Parseable function with an argument and return value |
|---|---:|---:|---:|---:|
| 4.5 | 384 | 0 | 384 | 384 |
| 4.6 | 369 | 0 | 380 | 384 |
| 4.7 | 289 | 60 | 364 | 382 |
| 4.8 | 90 | 152 | 359 | 378 |
| 5 | 2 | 279 | 182 | 317 |
| 5.5 | 1 | 305 | 159 | 274 |

Counts are out of 384 replies per release. Every row uses the 512-token cap. Code block closure uses matching fence lines. The [parser](parse.py) also accepts unfenced definitions and a parseable function before a cut-off. This structural check can count a helper, an early return or an incorrect calculation. The seven refusals for Opus 5 remain in the denominator.

The exploratory difference between 4.8 and 5 was 15.89 percentage points [11.20, 20.57] for extraction and 46.09 [39.06, 52.86] for fence closure. These outcomes were selected after seeing the study. [Levels](results/discovery_levels.csv) and [paired gaps](results/discovery_gaps.csv) use the 96 situations as sampling units. The extra settings on a 24-situation subset (96 replies each) bring the [reused total](results/discovery_items.csv) to 2,496. This analysis adds no model calls.

From the repository root, `uv run python -m experiments.delivery.assess` recomputes the statistics offline. Only a custodian with the original private outputs can run the parser anew using `--export`. The [protocol](protocol.md) separates discovery from a prospective test of the effect of a larger output budget or a request for code first.

## When do the two changes occur?

[Paired differences across releases](results/transition_checks.csv) use the same situations in all endpoints. For a definition with a return expression, the loss was 1.04 percentage points from 4.7 to 4.8 and 15.89 from 4.8 to 5. The later loss, from 5 to 5.5, was 11.20 points. Comparing the last two losses directly gives 4.69 points with an interval of −3.91 to 13.28. For the coding prompts alone the change in openings measured by same-prompt distance was 12.85 points greater on the earlier of the first two steps. The timing therefore differs even when we hold the task fixed.

All differences in the table use earlier minus later. Positive values for the function outcome indicate a loss. J and same-prompt distance are symmetric. `favorable` credits every refusal as a hypothetical extraction. `matched24` compares adaptive and disabled settings on the same 24 situations. Intervals are pointwise, with entire situations resampled within topic. The exploratory comparisons reuse the original responses. Run `uv run python -m experiments.delivery.timing` to check them.
