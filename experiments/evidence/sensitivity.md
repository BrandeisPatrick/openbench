# Can we see a difference even if we cannot name the method?

This supplementary analysis follows inspection of the two 4B models, including their held-out results. We wrote it before scoring any other checkpoint, including the primary 8B pair. The [original protocol](protocol.md), [analysis](https://github.com/BrandeisPatrick/openbench/tree/ad943d114aa03468df7036e7e3e60d58143e5df5/experiments/evidence) and [locked weights](https://github.com/BrandeisPatrick/openbench/blob/d6771b49314e0213276dfbb61376c54134e3e0f4/experiments/evidence/results/direction.json) stand regardless of the outcome. No new inference, fitting, replacement thresholds, selection of probe subsets or revision of the original decisions. These are descriptive checks.

## Do the models respond differently?

Compare the two answer distributions on each short test prompt. Use all 10 student comparisons and 12 negative controls. For each of the two independent draw blocks b, let r_b be the difference between the one-hot choices from the two models. Use all four categories including invalid. Average half of r_0 dot r_1 over all matched prompts and multiply by 100. Under independent draws this estimates 50 times the mean squared Euclidean distance between the models' answer distributions. Reversing the roles gives the same result. This calculation is blind to which method is expected to score higher. Large differences in opposing directions can cancel in an average signed score and still be visible here.

Report without clipping, with the original stratified family resampling and two-sided 95% intervals. Repeat using the second parser. For a sensitivity range, let each invalid choice independently become any of the three options or stay invalid. Minimize and maximize the contribution to the observed estimator per prompt. Include the lower 2.5th percentile of the resampled minimum. These are sensitivity analyses of the observed draws. They cannot recover latent answers or identify the reason for a difference. Release anonymous counts of four-choice patterns within family for both parsers, aggregated across items, forms, values, relevance, suggestions and answer positions. Cross-check the results against the original agreement matrices wherever available.

## Would any linear weighting of the three averages suffice?

Use exact empirical vectors of differences in evidence tracking, selective uncertainty and suggestion following. The question is whether a linear score could place every target strictly above every control using just these three averages. We do not train a second classifier.

Check two fixed sets.

1. Common baseline. Use the three MOPD versus mixed-RL contrasts and the five parent or merge versus mixed-RL controls in the same projects.
2. Entire screen. Use the 10 student contrasts and all 12 negative controls from the protocol.

For each set, test for an intersection of the two convex hulls. A witness is two nonnegative weighted averages, one per class, each with coefficients summing to one, which give the same three coordinates. For any linear score, some target must then score at most as high as some control. No single threshold on that score strictly separates the two classes. A witness concerns these empirical, signed mean differences only. It says nothing about nonlinear decisions, uncertainty filters, distributional information, additional inputs or the population of future models. Absence of a witness gives no evidence of transfer.

Enumerate supports in increasing order of total size up to five, with at least one contrast per class. There are five equality constraints, three for the vector and two for the sums. If a solution exists, a vertex of this bounded feasible set uses at most five positive coefficients. Use integer counts in a common unit and exact rational arithmetic for certification. Give one witness without optimizing the weights of the behavioral score. Check intersection again separately in each draw block and omitting each of the 24 held-out families in turn, keeping each remaining family equally weighted. These repetitions measure sensitivity to the sample. They are not independent replications.
