# Specialist integration

## Published scores

[Wu et al., version 2](https://arxiv.org/html/2608.27409v2) supply Table 1 for mixed RL (Mix), multi-teacher on-policy distillation (MOPD) and full-parameter task arithmetic (TA). Table 6 supplies all remaining full-parameter merges. [Ma et al., version 1](https://arxiv.org/html/2606.30406v1) supply Table 2 for all six integration strategies. We use the four benchmarks common to both reports. The instruction columns occur in opposite orders in the two papers. The canonical order in `published/scores.csv` is AIME25, AIME26, IFEval, IFBench. [Fu et al., Table 2](https://aclanthology.org/2026.acl-long.1878.pdf#page=5) supply a separate example of marginal accuracy and compliance for Qwen3-4B in `published/mathif.csv`.

Run `python -m experiments.fusion.profiles` from the repository root to rebuild the derived CSVs. Each component in `contrasts.csv` is left minus right in percentage points. The gap is mean instruction change minus mean math change. Its extrema put all weight on one benchmark per domain, using a common weighting across methods. The rounded limits allow each source number half a displayed unit of rounding error. These ranges quantify sensitivity to scoring choices. Item-level sampling uncertainty requires the underlying responses. The example in `joint_bounds.csv` uses the printed marginal percentages as given.

## Paired science pilot

Run `python -m experiments.fusion.pilot --size 4b --run` in a Qwen3-compatible vLLM environment on a single BF16 GPU. The program loads four [pinned checkpoints](models.json) in fresh processes, in the order parent, Mix, MOPD and Merge (TA). Plan for 32.2 GB of weights plus cache and environment overhead. The optional 8B configuration uses a different backbone and another 65.5 GB. Reserve any later confirmation for fresh problem families. No launch, billing, upload or pod management happens inside this command.

The 24 development questions have integer answers and executable keys in `probes.py`. Each has 6 draws under each of three prompts. Plain requests a standard result line. Footer permits work and adds a three-line report. Compact requests only that report. The two constrained forms use the same tag, word count and numerical problem. The syntax check covers the tag, word pattern and result line. It does not evaluate the truth of the method label. Numerical scoring extracts one integer or integer-valued decimal from the last nonempty line, allowing an incorrect format. Empty, ambiguous or capped answers receive no credit. Inspect raw parse errors before interpreting a difference.

The primary exploratory contrast is the decrease in numerical accuracy from plain to footer. Footer minus compact is a separate check for restricting visible work. The number of instruction tokens also changes. Report grammar and joint success separately. The summary gives mean fractions or tokens, then paired differences and percentile intervals in percentage points from 5,000 resamples of whole problems. A same-model check compares the first and last three draw indices. Agreement uses pairs of valid answers. Wrong-answer agreement requires at least two parsed errors per item. The summary reports coverage. Pass@3 uses the finite-sample estimator with all six attempts. All token counts are completion counts.

The runner checks model revisions, chat templates and a manifest of inputs. A retry skips complete, validated checkpoint files and restarts interrupted checkpoints. Re-score with `python -m experiments.fusion.pilot --size 4b --score-only`. Raw records contain prompts, answers, finish reasons, seeds, token counts and environment versions. The folder is `runs/fusion-4b/` unless overridden with `--out`.

## Archive on a trusted machine

Transfer outputs to the experiment checkout before releasing temporary storage. With the repository's data dependencies and an authorized Hugging Face login, run

```sh
uv run openbench data push runs/fusion-4b
uv run openbench data verify fusion-4b --remote
```

The dataset defaults to private storage in `configs/data.yaml`. Check the manifest and publish only appropriate derived data. Keep access keys and raw runs out of Git.
