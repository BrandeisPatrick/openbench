# Who wrote the calculation and who chose the answer?

[Follow-up plan](protocol.md) · [Prompt and panel](design.py) · [Scoring](metrics.py)

On 96 existing problems, a writer produces a calculation with no options. A reader sees a verified answer or a calculation written for either the record shown or its alternative. The same drafts are shown to all readers in the group. We include every draft regardless of correctness, length or formatting. The writer and record assignment are hidden from the reader.

## Findings

None of the three student pairs or five controls met the [decision rule](results/screen.csv). The difference in influence, mixed RL minus student, was −3.30 points at 4B, −15.17 at 8B and +0.63 at 9B. At 8B, even with the verified answer supplied, only 84 of 1,152 mixed-RL responses and 374 of 1,152 student responses gave a valid choice. The [interface study](../choices/) repeats these trials with a one-token response constraint.

The [role comparison](results/roles.csv) asks why a model benefits from reading its own draft. In Tülu 3, tracking rose 31.3 points at the preference step. Changing the writer while holding the reader fixed accounted for 25.5 points on average. Changing the reader accounted for 5.8. These are differences under supplied calculations.

## Verify the public results

From the OpenBench root with Python 3.12 and NumPy, run

```sh
uv sync
uv run python -m experiments.evidence.drafts.analyze
```

No model or private data access is required. The verification checks the original and follow-up metadata, template-level counts and all reported comparisons.

## Run on a prepared GPU

Use the same [environment as the original acquisition](../README.md). The first command prints the sample plan. The second writes the separate private run `runs/evidence-drafts-v1` and can resume from the last verified job. The third verifies the acquisition without loading weights.

```sh
python -m experiments.evidence.drafts.run
python -m experiments.evidence.drafts.run --run
python -m experiments.evidence.drafts.run --verify
```

With both private runs and the original [public aggregates](../results) available, export and compute the tables in a fresh replication checkout.

```sh
uv run python -m experiments.evidence.drafts.aggregate
uv run python -m experiments.evidence.drafts.analyze --write
```

## Reading the tables

All effects and rates are on a 100-point scale. Each reader and condition uses 1,152 prompts. The same 384 drafts from one writer are seen across both record conditions, all rotations and all readers within a group. We resample whole templates within subject, preserving that reuse. There are 24 templates. Repeated queries do not increase the number of training runs.

| File | Interpretation |
|---|---|
| `reader_counts.csv.gz` | Per template, rotation, draw block, source and condition, counts of the correct answer, competing number, insufficient information or invalid. Each row covers eight decisions per parser. Direct counts reuse the exact four-instance subset of the original experiment. |
| `writer_counts.csv` | Per template and block, counts of the last numeric literal matching the correct number, its rival or neither, along with nonnumeric and capped drafts. The parser recognizes integers and decimals with optional signs and thousands separators. It does not check mathematical equivalence. |
| `provenance.json` | Public source checksums, acquisition metadata and the original response hashes for the direct comparison. |
| `reader_levels.csv`, `writer_levels.csv` | Observed rates, token totals and intervals. Key trials supply the correct value. Matched and swapped rows share the writer's drafts. |
| `summary.csv` | Tracking with direct responses, a supplied answer, matched or swapped calculations and each model's own calculation. Empty own-draft cells mean that model only read drafts. Influence is half of matched minus swapped tracking, averaged over the same writers. |
| `screen.csv` | Influence for mixed RL minus the candidate or control. `mix_drafts` and `mopd_drafts` isolate a particular writer. `lower95` is the one-sided 95% lower bound. The full decision uses the additional checks in the protocol. |
| `roles.csv` | First minus second for tracking, influence and the symmetric writing and reading components of own-draft tracking. The last two rows compare the final RL change with the preceding preference change. |
| `decision.json` | Outcome of the exploratory follow-up only. The original decision is unchanged. |

A large influence can reflect use of intermediate numbers, mathematical work or the stated answer. It need not indicate trust in a writer. A small influence can also result from ignoring all calculations.
