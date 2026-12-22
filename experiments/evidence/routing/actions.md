# Does the instruction specialist stand out on rewrites?

This is an exploratory analysis selected after examining all the original comparisons and the swaps. In the task columns of the original reference-based test, all eight student-minus-alternative differences were positive on rewrites. They are dependent. There are only three students, and two come from the same project. This observation motivates the analyses below. No new experiment or decision threshold is implied.

## Two possible explanations

The student might resemble the instruction specialist more than the alternatives on rewrites. It could also resemble that specialist across all tasks, because it shares a characteristic opening. In each comparison and for each candidate task t we report two quantities.

1. **Assigned.** On task t, compare similarity to specialist t with the mean similarity to the other two specialists. Subtract the same measurement for the alternative checkpoint. This is the original task contribution to A.
2. **Interaction.** Keep specialist t as the reference, even when asking for a different action. Subtract from Assigned the mean of those same contrasts for the two other actions. An advantage that is constant across tasks cancels. An interaction can still reflect writing conventions, competence or shared training data.

To check how sensitive the observation is to the wording, we separately compute both quantities for each of the two instruction sets. The action text, its placement and some constraints differ together. We also drop each of four evaluation topics in turn. All comparisons use the original features, weights and four draws per case and wording. We retain all 15 comparisons from test A and all three actions. In a separate diagnostic we report the corresponding two effects using the task references already available for B, where the references come from 4B and exclude teacher queries.

## Uncertainty and scope

For the 90 A estimates (15 comparisons × three tasks × two quantities), resample the same 48 situations for all estimates, with replacement within topic. Use the 10,000 resamples from the original study. Alongside the ordinary paired 95% intervals we give simultaneous bands over those 90 entries. In each resample take the maximum absolute displacement from the observed estimate divided by its bootstrap standard deviation. Use rank 9,500 as the common multiplier of each standard deviation. Zero-variance columns contribute zero. These approximate bands concern variation across these situations for this particular family of summaries. They do not cover the earlier search over probes, training runs, the wording checks, omissions or B. For B, use the original paired bootstrap with the independent 4B discovery resample and present ordinary unadjusted intervals.

This analysis neither changes the original equally weighted test nor establishes transfer to a fresh project. Equal signs across shared checkpoints are not independent replications. A useful next experiment would hold out instruction families and training projects together.

## Files

- `wordings.csv.gz` gives similarity to a teacher on a given task relative to the other two teachers, before model subtraction, in unscaled units. Columns list the requested action then the reference teacher. Each row averages draws and the three text representations for one evaluation situation and one wording. `if` denotes the rewrite task or instruction teacher.
- `action_inputs.json` binds those summaries to the original data. `actions.csv` includes A and B in points. Both use the columns `assigned` and `interaction` as values of the measure field. `first` and `last` refer to the two instruction sets in A. Blank cells are outside this analysis.
- `uv run python -m experiments.evidence.routing.actions` checks all results offline. In a separate reproduction checkout with the original opening archive and public aggregates, first run it with `--export`, then `--write`.
