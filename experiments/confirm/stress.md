# Additional checks on unused first-versus-last decisions

This plan follows [our extractions on the three standard panels](selection.md). It uses existing 4.8 and 5 replies. We already know other outcomes on these panels, including the primary and strict indicators and alternate-position opening scores. We have not computed first versus last eligible block decisions on these additional responses. The analysis is exploratory and shares problems, a service, prompts and a team with prior work.

## Measures fixed before the additional scoring

Use the same closed, Python-labeled or untyped blocks and static test as [selection.py](selection.py). Choose by position before inspecting Python syntax. The first and last rules take the respective block from the eligible list. No block means failure. For each rule the gap is acceptance at 4.8 minus acceptance at 5, in percentage points. Let H equal the first gap minus the last gap. For the original assigned positions on the matched panel, 4.8 and 5 had first-block counts of 334 and 157, and last-block counts of 98 and 136 out of 384 each. These results are already known.

## Alternate positions

Use the 768 additional coding calls from 4.8 and 5 on all 96 matched problems, with the two instructions opposite their assigned positions and two draws each. These are fresh replies relative to the first/last calculation. They do not add problems. Evaluate three directional comparisons together with two-sided 98.33% intervals (tail probability 0.025/3). Use 20,000 paired draws of whole problems within the same four topic strata with the same generator, seed 22122026 and linear percentiles.

1. The first gap is positive.
2. The last gap is negative.
3. H is positive.

Require the relevant bound to clear zero strictly for each. Report a supported difference of gaps when condition 3 passes. Call both individual directions resolved only if all three pass. Report all estimates regardless. Also compare H with the earlier assigned value by a paired problem bootstrap using the same cases.

## Other settings and previously run interventions

Use both thinking settings on the original 24 paired problems at 4.8 and 5, including the already scored adaptive responses. Report H in each and their difference. The disabled setting supplies 192 additional replies. Use all four transfer conditions on 48 problems, one draw for each of two specifications. The first/last outcomes for the 512-token standard prompts are already known. The other three conditions contribute 576 additional replies from these models. Other selectors have been inspected on the transfer conditions.

Report H under each transfer setting, the change from 512-token standard to each alternative, the code-first change at the larger budget and the difference between the two code-first changes. All comparisons in this section are descriptive with pointwise 95% intervals, preserving every paired prompt for a problem, using the same resampling scheme. Retain every refusal, capped reply and missing block. No generated program runs. Do not infer that an extracted function works or that any difference identifies a private training procedure.
