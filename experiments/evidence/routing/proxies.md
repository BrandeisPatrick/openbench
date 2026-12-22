# Can specialists from a different project replace the teachers?

This is a post hoc diagnostic on existing responses. We selected rewrites after seeing all the task, wording, control and swap results. We do not have new training projects for validation. We have not previously calculated the following comparisons to specialists from a different project. We fix one rule for these comparisons.

## Reference assignment

Keep the data that each target produced fixed. For each candidate opening use the three specialists from a *different* training project, answering the same question with the same task and wording. A candidate includes a student or one of the comparison checkpoints. Neither the target nor its training teachers are used as the reference.

- For both Qwen3 sizes use only the SmolLM3 specialists. Treat the two Qwen3 sizes from Wu et al. as one project.
- For SmolLM3 use the mean of the Qwen3 4B and 8B specialist scores.
- For Qwen3.5 9B, Tülu 3 and Olmo 3, use equal weights for those two projects. The Qwen3 4B and 8B groups each have weight one quarter and SmolLM3 has weight one half.

No weights, task labels, features or cutoffs depend on the results with these substitute specialists. This compares external models. It does not infer who taught the target, and there can be shared pretraining, data or conventions.

## Focus

Use the same measure as the rewrite contribution to A. On a rewrite request, subtract mean agreement with the external math and code specialists from agreement with the external instruction specialist. Compare this score across the two target checkpoints. We inspect whether the gap stays positive on both sets of instructions and whether the paired 95% interval excludes zero on the positive side. We report the same diagnostic for all ten student comparisons and twelve controls. For the narrower comparison with mixed RL report the three students and five matched controls. We will also report the ordering, in particular whether every student ranks above all available alternative checkpoints in its group. Equalities count against strict ordering. Neither test revises earlier decisions.

Use 10,000 paired resamples of 48 evaluation situations within topic, as in the original opening test. Provide a simultaneous band over these 22 rewrite comparisons using the bootstrap maximum rule in [actions.md](actions.md). This addresses the given finite set of comparisons only. Report every comparison and the same descriptive results on solving, programming, the three-way average and the three interactions with overall specialist preference removed. No additional significance rule is used on these other measures.

## Reproduction

`proxy_scores.csv.gz` gives the specialist preference by reference group, candidate, situation and instruction set in unscaled units. Rows record the action then the specialist. The matched-project entries are unnecessary and excluded. All three candidate sizes in the first two projects have at least one external source. `proxy_inputs.json` gives provenance and the fixed weights. `proxies.csv` reports the differences in points, including the checks and the focus indicator for rewrites. A blank indicates a calculation outside this diagnostic.

Verify with `uv run python -m experiments.evidence.routing.proxies` from the project root. In a separate replication checkout with the private opening files, use `--export` then `--write` to generate the summaries.
