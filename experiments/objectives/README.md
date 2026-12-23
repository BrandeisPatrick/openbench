# Which training objective changed?

[Paper](https://github.com/BrandeisPatrick/manuscripts/blob/main/post-training/paper.pdf) · [Earlier weighting tests](../identify/) · [Numerical reward study](../penalty/) · [All results](results/)

Here a training label can mean a specialist's domain, a mixture of datasets, or an explicit loss multiplier. The tasks use different information. A specialist and a student can display the same math gains even when one learned from rewards and the other learned from a teacher.

## Results and design sequence

All work is exploratory. Each design document states what we had already seen.

1. [Specialist identification](https://github.com/BrandeisPatrick/openbench/blob/30de61a38073f56254f0220d57538b57e05c4659/experiments/objectives/protocol.md). Estimate three domain profiles from RL experts of two Qwen3.5 sizes. Identify each single-teacher student at a third size from its gain over the parent. At a 16,384-token limit this gives **8/9**, compared with 3/9 from raw scores and 7/9 from the largest gain. On the six students in Sun et al. both gain methods get 6/6. A gap rule calibrated on experts also accepts 14/18 mixed controls as single-source. There is no general test of specialist identity in this result.
2. Restrict a two-student ordering test to questions outside both candidate specialties. The centered product of question-level differences gets **3/9**, against 9/9 on the two specialties. In 1,809 of 2,000 shuffled question alignments the outside score did at least as well. In a separate five-domain study on aggregate scores, varying backbone and adaptation within Wu et al. gave 18/20 outside orders after removing reversals of the same comparison. Calibrating instead on Wang et al. gave 22/40, with the same Wu targets reused.
3. [Number and identity of domains](https://github.com/BrandeisPatrick/openbench/blob/00a022fb3a3543f1cb9e076b48ba43f8d9605674/experiments/objectives/breadth.md). Comparing raw gains to the seven subset directions gave **2/7** on the complete three-domain grid in Yu Li et al. [Specialist calibration](https://github.com/BrandeisPatrick/openbench/blob/225f626b7acade11643d08700ee56bf18ed23c43/experiments/objectives/scale.md) then used the three singleton gains as scales. Thresholding at half the respective scale gave 4/4 on the remaining mixtures but only 5/10 on additional single-domain profiles. The latter include different starting models. This was a repair after inspecting the data.
4. [What changed between endpoints](https://github.com/BrandeisPatrick/openbench/blob/3decfa00ecca1d1361453860d474d063c046d5e3/experiments/objectives/changes.md). The largest gain identified all nine additions to nonempty training mixtures in that grid of seven profiles. Requiring the largest gain to clear a threshold high enough to retain all nine leaves at least 14 false calls among 24 ordered within-domain controls. Without a threshold there are 20. Restoring a trained prompt on a fixed backbone reproduced a specialty signal 3/4 times in the main ordering and 2/4 in the reverse ordering.
5. Increasing one of two known loss multipliers in X. Li et al. gave 8/8 correct changes by nearest mean at the other size. A post hoc test using only the sign of the math change tied it. After adding decreases and a zero vector for no change, the closest mean gets 6/8 real changes and falsely reports change on 8/24 directed seed comparisons. The 24 use only 12 distinct seed pairs. This latter rule differs from the minimum-gain threshold, which accepts only 2/8 changes and 6/24 controls. The latter threshold uses the smallest strictly positive maximum. A zero-floored alternative includes nonpositive maxima. Adding both multipliers as a possible change uses sums and differences of the two prototypes. All direction and no-change prototype analyses are retrospective.

## Reproduce

```sh
uv run python -m experiments.objectives
uv run python -m experiments.objectives --export /tmp/openbench-objectives-fresh
uv run python -m pytest -q tests/test_objectives.py
```

The first command checks 30 numerical tables against the committed files. The second requires a new or empty directory. The shared questions are resampled within each suite, using the same resamples across models and budgets. The middle 95% ranges use 2,000 resamples and condition on the available training runs. They do not measure variability across training projects. No call to a model is required.

| Files under [results](results/) | Meaning |
|---|---|
| isolated, paired, abstention, randomization | One model, two-model ordering, expert acceptance rule, label and question permutations |
| external, external_pairs, distinct | Cross-project comparisons and count after collapsing symmetric pairs |
| breadth, serving, subsets | One versus all domains, cap-only control, all seven training combinations |
| scaling, mixtures, thresholds, precision | Calibrated effects, omission checks, descriptive separating intervals, rounding stability |
| edges, challenges, leave_profile, edge_cuts | Domain additions, controls and threshold sensitivity |
| multiplier, directions | Factorial comparisons, seed variation and post hoc diagnostics |

Suffix `_summary` gives totals. Suffix `_resamples` reports conditional resampling checks. Unresolved predictions count as misses. Changes in accuracy are percentage points. Length uses the logarithm of mean question-level output tokens. The two cap conditions are 16,384 and 8,192. The scores for the cap-only and external calibration checks use the recorded six-decimal changes. The mixed-source and broad cases have multiple training methods, so their labels refer to exposure, not to an algorithm.

## Sources

* [X. Li et al., Appendices A and C](https://arxiv.org/abs/2609.35347v1). [Public score files](https://github.com/LiXin97/DN-MOPD/tree/7a973203a765f6d54ec6e5457debd5015f90b667/reproduce) adapted to [anonymous question counts and token totals](../identify/results/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [design.py](design.py) checks their hashes and the design files.
* [published.py](published.py) stores computed means from [Sun et al. Table 1](https://arxiv.org/abs/2609.23697v4), [Wu et al. Table 5](https://arxiv.org/abs/2608.27409v2) and [Wang et al. Table 3](https://arxiv.org/abs/2602.12566v4).
* [gains.py](gains.py) records contrasts from the same sources and [Y. Li et al. Tables 4, 8, 12](https://arxiv.org/abs/2507.17512v1), [Ma et al. Table 2](https://arxiv.org/abs/2606.30406v1) and [Hua et al. Tables 4–6](https://arxiv.org/abs/2612.32062v1). The repeated math row in Tables 4 and 12 differs by 0.01 point on one puzzle task. Both reconstructions give the same midpoint decisions.
* [changes.py](changes.py) negates the reported prompt removals from [Zhang et al. Figures 3b and 10b](https://arxiv.org/abs/2611.27376v2). These are interventions at inference with an unchanged backbone.
