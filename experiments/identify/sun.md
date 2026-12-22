# An external test across models and training prompts

This plan follows the [first working paper](https://github.com/BrandeisPatrick/manuscripts/blob/88a184326618456717527796867f2acb12b89d86/post-training/paper.pdf). We looked for external experiments with a factorial comparison of weighting rules. We found [Sun et al., Distill What You Trust, v4](https://arxiv.org/abs/2609.23697v4), Appendix C.5, Table 11. We have read the abstract, setup, table structure and some results, including the reported direction of the overall gains. We have accessed the table to establish eligibility. We are recording the analysis before computing these classifications. This is exploratory secondary analysis. There is no claim of a blind test or of new training.

## Question

Does a companion trained on another mix of prompts help identify a change from a uniform teacher pool to adaptive token weighting? The methods differ from the Qwen3.5 study. Here all specialists can contribute on the same token. There is no reason the projected effects must agree between projects.

## Data

Use exactly the three conditions in Table 11, each with two training mixtures (SingleCap and MultiCap) and two allocation rules (Uniform and TrustMOPD). The original condition uses SmolLM3 and the authors' default prompts. The prompt intervention holds SmolLM3 and its teachers fixed. The model intervention changes the initial student and teachers to a DeepSeek-R1-Distill-Qwen-7B family while retaining the default prompts. Use the three domain means in the order mathematics, code and instruction following. Treat one reported five-seed mean vector as one observation. The two SmolLM3 conditions have a common initial student. The underlying per-seed vectors are unavailable in the table.

## Primary comparison

Fit on the original SmolLM3 condition. Test the SmolLM3 prompt intervention against the DeepSeek model intervention. Neither test condition is used in fitting. The calibration condition still shares a backbone with one and a prompt source with the other. For each training mixture independently, subtract its Uniform profile from its TrustMOPD profile at the calibration condition. Project each test difference onto this vector and divide by its squared norm. Apply the original thresholds of minus and plus one half. Use all four combinations of test rules. The correct labels are no change twice and one switch in either direction. A tie gets no credit.

Our proposed reference is a Uniform pair trained on the **other** mixture. Compare this adjustment against raw scores and subtraction of the corresponding initial students, separately and pooled over the two mixtures. Predict that the proposed adjustment both reduces false alarms relative to raw and improves total correct decisions over the initial students. There are only eight constructed comparisons, four unchanged, sharing controls across mixtures. The two settings contribute the same number. An always-unchanged rule gives four. Report failures. Also report whether the order is correct and the best number possible at the fitted scale with a separate optimal offset for each four comparisons.

## Crossed checks

Repeat with the same six-cell grid and orientations below. The first row is the primary comparison. Each row uses both mixtures. These comparisons share training runs.

| Factor that changes | Calibration | First test condition | Second test condition |
|---|---|---|---|
| Both | Original | Prompts | Model |
| Model and teachers | Prompts | Original | Model |
| Prompt source | Model | Original | Prompts |

Test the alternative companion where TrustMOPD is used on both sides of the other mixture. Also include both deliberately switching companions. As a measurement check, repeat using the reported Overall scalar, matching the other choices. Do not select the better representation after scoring.

## A stronger interpretation to challenge

Can the adaptive direction transfer across training algorithms? Replace the calibration vector by the average adaptive-minus-unit domain accuracies from all nine matched Qwen3.5 size and seed combinations at 16,384 tokens. Use the same domain order, weight the two suites within a domain equally and use the raw percentage-point scale. Test the same 24 paired judgments. Report all three settings, keeping the primary eight separate. This tests an intentionally broad hypothesis about weight adaptation. The algorithms, prompts, graders, student families and teacher pools differ. A failure cannot isolate which difference prevented transfer.

## Precision

Check the three-domain decisions against the precision of the published numbers. Permit each distinct printed mean to vary by half the last decimal place, sharing a value on each repeated occurrence. Bound the signs of the two decision inequalities by interval arithmetic. A stable decision must stay strictly inside one region. Record any unresolved sensitivity. Do not interpret numerical rounding stability as uncertainty across training seeds. Do not form confidence intervals or significance tests treating recombinations as independent runs. No external training or paid requests are part of this analysis.
