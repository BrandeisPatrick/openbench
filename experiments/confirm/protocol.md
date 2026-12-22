# Confirming the opening and extraction comparison

This document, the problem bank, pinned order and analysis are frozen before any requests for this panel. The first [96-problem study](../shift/protocol.md) motivated the specific contrasts. The [48-problem follow-up](../delivery/protocol.md) changed instructions, placement and the number of draws. It supplied no second draw for the distance calculation. No response in either study counts as a new observation here.

## What constitutes replication?

Let a, b, c and d be Opus 4.7, 4.8, 5 and 5.5. All calculations in this section use the originally assigned placement on the fresh problems. We use four paired statistics with a common family of two-sided 98.75% Bonferroni intervals. We use the fixed mean over 96 problems, 20,000 NumPy default_rng draws with seed 22122026, 24 whole problems sampled with replacement within each of four topics, and linear percentiles at 0.025/4 and 1−0.025/4. Keep every release, task, instruction, placement and draw together. The unit is a problem. The intervals condition on these calls and are not estimates of variation across labs or service deployments.

1. **Opening contrast D.** On coding prompts, compute distance(a,b) minus distance(b,c). Distance is the original same-prompt unbiased squared maximum mean discrepancy estimator times 50 with the original 128-normalized-character kernel. Average the two instructions equally. Predict D > 0.
2. **Extraction contrast L.** Let F be the percentage of replies passing the original static function extractor and G(v,w) = F(v) − F(w). Use G(b,c) − G(a,b) in percentage points. Predict L > 0.
3. **Parser contrast P.** The original stricter rule requires a top-level qualifying function in a closed, parseable block. On exactly the same replies, subtract G(b,c) from its strict counterpart. Predict P > 0.
4. **Original opening contrast E.** Apply the original task-centered cross-instruction score J to solve, code and rewrite. Use J(b,c) − (J(a,b) + J(c,d))/2. The prediction for this new panel, motivated by the earlier negative result, is E < 0. This prediction differs from the first study's positive prediction. The first decision stands.

Call the **paired reversal** replicated only if D and L both have strictly positive lower endpoints. P and E have separate decisions. Neither can rescue a failure on D or L. A negative excess replicates only with a strictly negative upper endpoint. No unique-maximum, timing, accuracy, private training or code execution inference follows. The three adjacent losses, three distances, and direct b-to-c loss are reported even if the reversal fails.

## Matched collection and placement

Use 96 previously unused, authored quantitative situations in the same four topic strata. They may share mathematical operations with earlier items. This is a new problem sample and acquisition by the same project. The service and research group are shared.

Use the six existing instruction strings, two calls per prompt, low effort, adaptive thinking, default sampling, a 512-output-token cap, a single user message and no other messages or tools. In each topic, shuffle with seed 2026122201 plus the zero-based topic index, and use each of the four instruction position pairs six times. An assignment fixes both positions across tasks, versions and draws. This gives 4,608 matched requests. Discard no empty, refused or truncated replies. Use only visible text. Do not execute generated code.

Cross both coding instructions with the other position on every problem. These 1,536 additional calls let us estimate all four ordered placement pairs on the same 96 problems. Each instruction appears both before and after the facts. For each pairing, use only the two draws at the corresponding position per instruction. These comparisons overlap. They are not independent replications.

## Further checks

Report the same three coding contrasts for each placement pair and the equal average over all four. Compare before/after (the order in the earlier transfer test) with after/before using paired differences. Also report the original assigned before/after subgroup as a description. Report the 32- and 64-character coding distances and task excess, definition markers at characters 128, 256 and 512, and signed and symmetric binary extraction changes. Check whether the reversal retains its sign if each topic is omitted. Decompose the gap by strict and primary acceptance, and check how many additional primary successes would satisfy the whole-block rule by closing only an unfinished final Python fence. This is a static change to scoring. All these checks and single-step estimates use descriptive pointwise 95% intervals where calculated, with no extra confirmatory decisions.

## Acquisition safeguards

Use one interleaved, shuffled global Message Batch at a time, with 48, 24, 16 and 8 complete problems respectively. Each batch includes all four releases and both instruction orders on its coding items. Positions and topics are balanced across the full panel. Each batch can proceed only after every earlier request has a unique, successful receipt, valid model and settings, and actual usage plus a full reservation for the next batch fits the authorized allowance. Reserve 400 input tokens and the full output cap at standard [Batch rates](https://platform.claude.com/docs/en/about-claude/pricing). Allow at most $27.20 for this panel and $55 across the Opus studies. Stop rather than overspend or retry uncertain submissions. During collection inspect only operational status, metadata, completeness, usage and model identity. Do not assess any contrast before collecting all four batches. No confirmatory claim if the panel is incomplete.

## Audit trail

`python -m experiments.confirm.run` prints the offline plan. The frozen release code, features, parsers and analysis are versioned together. Publish numeric reply indicators, per-problem scores and summary statistics with hashes. Raw text and service identifiers remain private. The independent reproduction checks will use a separate implementation of the central contrasts. This decision rule predates those checks.
