# What makes a model repeat an answer?

This exploratory analysis reuses the two draws from each held-out prompt in the original study. The choice, calculation, interface and opening results were known when we specified it. The original analyses already examined accuracy and within-model agreement. We add a decomposition by correctness and measure how often the second sample adds a possible correct answer. There are no new runs, significance gates or changes to the original decisions.

## Comparisons

Use each of the 36 checkpoints, the ten student comparisons and twelve controls, including four stage changes. In Tülu 3 and Olmo 3, also subtract the preference step from the final RL step, giving the same contrast as in the original tracking test. A prediction that final RL concentrates answers more strongly would suggest a positive difference in agreement. A concentration on correct answers would appear in the contribution of two correct choices. An ordinary preference update may have the same effect.

Use the exact parser and the fixed semantic answer order. Report complete and incomplete questions separately. Focus on complete questions because the keyed answer is numerical. Use all 192 held-out problems in the short formats together. Also compare the 24 field problems with a 512-token work condition to those same 24 in the short field format. Match options, case, fact, relevance, advice and position. The instruction, length cap and sampling seeds differ across formats.

## Accounting

A pair includes both responses to one fully specified prompt. Give missing or capped responses a single invalid category. The exact match rate on these four categories equals the sum of three disjoint fractions of all pairs.

- The two answers are correct.
- Both give the same incorrect valid choice, including the same unnecessary abstention.
- Both are invalid. They need not match as text.

Also report the mean of the two individual accuracies and the fraction with at least one correct response. The difference between the latter and former is half the fraction with exactly one correct answer. This is an oracle gain. It requires knowing which answer is right. We did not give the model a second chance conditioned on the first answer. These counts do not measure diversity in hidden or written reasoning. Two draws do not estimate gains from larger sample sets without stronger assumptions.

[Karouzos et al.](https://arxiv.org/abs/2604.16027) study how diversity depends on training stage and correctness. [Zhang et al.](https://arxiv.org/abs/2602.11792) study repeated reasoning on seen and unseen RL prompts. Here we can measure repeated final choices. We do not know whether any prompt was in a particular training set.

## Observed changes on complete short prompts

There were 6,912 pairs per checkpoint. All entries are changes in percentage points. Agreement includes two invalid replies. Subtracting twice the preference checkpoint from the other two stages compares the sizes of the two changes. The difference in agreement was −3.85 points for Tülu 3 (95% interval −6.89 to −0.81) and −0.51 for Olmo 3 (−2.97 to +1.95).

| Checkpoint change | Agreement | Both correct | Same valid error | Both invalid | Single-draw accuracy | At least one correct |
|---|---:|---:|---:|---:|---:|---:|
| Tülu 3, SFT to DPO | +11.40 | +4.08 | +7.13 | +0.19 | −0.27 | −4.63 |
| Tülu 3, DPO to final RL | +7.55 | +1.75 | +6.09 | −0.29 | +0.81 | −0.13 |
| Olmo 3, SFT to DPO | +3.57 | +4.30 | +0.26 | −0.98 | +5.65 | +7.00 |
| Olmo 3, DPO to final RL | +3.07 | +4.11 | −0.48 | −0.56 | +3.05 | +2.00 |

After seeing these estimates we split repeated mistakes into repeated numerical errors and repeated unnecessary abstentions. In the last Tülu transition they accounted for +2.23 and +3.86 points. In Olmo the corresponding changes were +3.26 and −3.73 points. The small net change in repeated errors therefore hides two opposing changes. The work format has a different response cap and a high rate of invalid answers. See [all comparisons](results/repeat_changes.csv) for both formats and missing information. Values are rounded separately.

## Data and reproduction

From the project root use `uv run python -m experiments.evidence.repeats`. A separate replication can build the files with `--export` from the original local raw run, then `--write`.

- `repeated.csv.gz` gives counts per pair of semantic choices conditioned on checkpoint, form, template, high fact and missing fact. In each index the first digit is draw 0 and the second draw 1. Labels 0, 1, 2 and 3 denote lower, higher, unknown and invalid. Matched is a subset of field, also included in the full short panel. Do not sum across overlapping panels.
- `repeat_inputs.json` links the joint counts to the original provenance. We verify model identities, both draw marginals and the available self-agreement counts. Work marginals are verified pooled over draws, as recorded in the original export.
- `repeat_levels.csv` shows all rates in percent. The number of pairs is per model. `repeat_changes.csv` compares percentages in points. Rows labeled RL step minus DPO step use final minus twice preference plus supervised. Unadjusted intervals resample 24 templates within subject 10,000 times, keeping all repeated conditions paired.
