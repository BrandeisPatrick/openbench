# Can the directional test detect even an idealized reward effect?

This diagnostic uses development data only. It is separate from the primary nearest-prototype predictions. We added it after inspecting the validation margins while the twelve fits were running, before seeing any fitted-model answers or identities. There is no change to the held-out questions, draw budget or classifier.

Use the 48 exact development prompts as separate hypothetical strata, including both wordings of each of 24 questions. Each observed table has 16 grades. Among them seven have all four outcomes. If a cell is absent and treated as impossible, reweighting alone cannot introduce it. An informative conditional comparison requires all four cells across the two samples. Thus at most seven prompts can inform the directional check in the empirical scenario. A second scenario adds half an observation to every cell to assess sensitivity to the assumption about zeros.

For each prompt draw 32 reference observations from the corresponding probabilities. Draw 32 comparison observations from probabilities proportional to the baseline probabilities multiplied by 4 raised to the reward. Repeat with 2 in place of 4, which halves the change on the log scale. Each model is an idealized reweighting of the four cells. There are no actual training runs in this calculation. Use all three reward rules, and share random variates across configurations. Simulate 2,048 panels per scenario. Count negative, positive and withheld decisions at the same two-sided 1/280 cutoff used for the sign diagnostic. The largest possible Monte Carlo standard error of any single fraction is 1.11 percentage points.

The scenarios do not bound power under either actual learning algorithm. They show the dependence on assumptions about rare outcomes and effect size under an explicit data model. They use separate simulated draws conditional on their probabilities. This does not make the development questions independent draws from a problem population.

Recreate the [table](sensitivity.csv) with `python -m experiments.grading_results.sensitivity` from the repository root. The code has no model dependencies.
