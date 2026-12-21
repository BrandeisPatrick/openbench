# Four-checkpoint pilot

This exploratory design was specified before inspecting any generated responses. The published benchmark contrasts were already known. No direction or effect threshold has been selected using this pilot.

The parent is Qwen3-4B-Instruct-2507. The three descendants in the comparison are Mix, MOPD and Merge from the same release. Each problem has three forms and six draws per form. All four checkpoints use the same 24 base problems, question order and sampling configuration. No model is excluded because it scores poorly.

## Primary question

Does requiring a structured answer change numerical accuracy differently under MOPD and Mix? For each question and checkpoint subtract mean footer accuracy from mean plain accuracy. Average this cost across questions. Compare MOPD minus Mix in percentage points. Use a two-sided 95% percentile interval with 5,000 resamples of paired base problems. Report the costs and both accuracy levels even if the contrast is small.

## Checks on interpretation

- Compare MOPD with Merge on the same cost. A similar shift under Merge weakens specificity. The parent is descriptive.
- Compare footer with compact to quantify sensitivity to a restriction on visible working space. Treat the contrast as a prompt intervention. No claim about training-time interference follows directly.
- Report footer grammar and joint success, parse failures, token caps, completion lengths, pass@3 and repeated-answer agreement with denominators. Check both general agreement and agreement among parsed errors.
- Compare costs from draws 1 to 3 against draws 4 to 6 within each model. Inspect item-level concentration and the effect of leaving out each question. Repeated samples cannot establish training-seed variance.
- A capped or unparsed response receives zero credit for accuracy. Recheck conspicuous parser failures separately without replacing the primary results. Do not drop cases for ignoring the required format.

The 24 problems are a development set. This experiment cannot certify a post-training detector. A later confirmation needs fresh question families, a rule chosen before inspecting new answers, additional training runs or model families and an explicit competing-recipe control. No Opus analysis is part of this pilot.
