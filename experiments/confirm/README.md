# Matched replication across four Opus releases

The [protocol](protocol.md) fixes the design, primary comparisons and decision rules for 96 [new problems](situations.tsv). The initial six-release comparison led to a specific question. On the same coding prompts, does 4.7 to 4.8 move openings more while 4.8 to 5 costs more extractable functions? Two additional contrasts address the scoring rule and the earlier three-task result.

- [Design](design.py) reuses the original instructions, settings and two calls per prompt. Every problem also receives both coding instructions in both positions.
- [Collector](run.py) previews the pinned request schedule with `python -m experiments.confirm.run`. A paid batch requires explicit `--submit` and a stage index (0 through 3). Use `--collect` with the same index to retrieve the existing job. Each stage keeps an intent lock, requires preceding batches and checks cost. Never repeat an uncertain submission.
- [Measurements](observations.py) apply the original static parser and opening features without executing generated code. [Analysis](analysis.py) separates the original placement assignment from the additional coding requests.
- [Tests](../../tests/test_confirm.py) use synthetic examples and the earlier public tables, with no inference orders.

This study is prospective at the protocol commit. A budget or collection failure leaves the main replication undecided. The [previous studies](../delivery/) keep their own decisions.
