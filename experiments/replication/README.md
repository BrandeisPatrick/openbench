# A prospective test of agreement with instruction specialists

[Training project](https://arxiv.org/abs/2609.35347v1) · [Released checkpoints](https://huggingface.co/collections/XINLI1997/dn-mopd) · [Protocol](protocol.md) · [New questions](situations.tsv) · [Model pins](pins.json)

After selecting rewriting in the [earlier study](../evidence/routing/), we specified this test on a third project. We compare label-routed multi-teacher distillation with two weight merges and the parent. We then ask whether a change in the relative weights of the teachers changes the score. The methods share a teacher roster, student initialization, training prompts, seed and number of updates. The intervention rescales more than one domain.

## What replicated?

We collected **172,800 response openings** across 30 configurations. The [prospective protocol](https://github.com/BrandeisPatrick/openbench/blob/877d38de9b020a0a6ae1588cc7959816aeece9a9/experiments/replication/protocol.md) predicted four positive differences on 96 new situations. All three specialist sets [passed the measurement check](results/teacher_checks.csv).

For each rewrite, compare the first 128 characters at most with the instruction specialist and subtract mean similarity to the math and code specialists. Multiply by 100 to get points. Label uses unit weights during distillation. DN normalizes by domain. The scores measure resemblance. They give no credit for correctness.

| Label minus alternative at 80 updates | 2B | 4B | 9B | Pooled | 98.75% interval | Met rule |
|---|---:|---:|---:|---:|---:|---|
| Parent | +0.93 | +2.78 | +1.96 | +1.89 | [1.53, 2.24] | Yes |
| Mean | +0.87 | +1.94 | +1.39 | +1.40 | [1.02, 1.80] | Yes |
| Sum | −0.47 | −1.82 | −1.08 | −1.12 | [−1.50, −0.78] | No |
| DN | −0.26 | −0.17 | +0.08 | −0.12 | [−0.42, 0.18] | No |

The adjusted intervals cover four pooled comparisons. They use 20,000 paired resamples of situations within topic. The tests also check each size, the four instruction conditions and two blocks of draws. The three sizes come from a single project. Intervals omit training-seed uncertainty.

**The choice of merge reverses the ranking.** Mean adds one third of the sum of the three specialist changes to the starting checkpoint. Sum adds the full amount. The [pooled scores](results/levels.csv) were 0.70 for Mean, 2.10 for Label and 3.22 for Sum. Label outranked Mean in all twelve combinations of size, wording and placement. It outranked Sum in one. The direct Sum minus Mean difference was 2.52 points (descriptive 95% interval 2.14 to 2.92). These two reconstructed controls lie along the same direction in parameter space before rounding. The prespecified ordering failed.

**The teacher-weight prediction also failed.** Label minus DN was −0.12 at 80 updates and −0.07 at 160 on new situations. Both methods used distillation. Their gap in this score cannot establish equivalence. A separate diagnostic without teacher responses did move. Similarity across draws on rewriting relative to the other tasks was 2.25 points higher for Label than DN at 80 updates (95% interval 1.34 to 3.16). Changing only the merge from Mean to Sum also changed this diagnostic by −2.80 points. These are descriptive checks.

**On the 48 repeated situations**, the [score built from other projects](results/transfer.csv) flagged none of six student comparisons and none of three controls. All three [intervals for rerunning the identical 9B parent](results/rerun.csv) included zero. One rerun cannot estimate a false-positive rate. The release has no matched mixed-RL checkpoint, so that part of the earlier experiment remains unreplicated.

### Correction to the supplemental transfer intervals

The [original plan](transfer.md) names nine comparisons, but the specified order statistics, ranks 83 and 19,917 out of 20,000, correspond to six two-sided comparisons at a 5% family level. We caught this discrepancy after viewing the results. We retain the [original calculations](results/transfer.csv) and [report both sets of endpoints](results/transfer_correction.csv). For the intended nine comparisons we use ranks 55 and 19,945, rounding the tail probabilities outwards. All nine flags are unchanged. The pooled upper endpoints for Label and DN against Sum are still below zero. The primary replication uses a separate calculation with four comparisons.

## Reproduce the numbers

With Python 3.12 run these commands at the repository root. All three checks use the public numerical data offline. They require neither a GPU nor the model replies.

```sh
uv sync
uv run python -m experiments.replication --check
uv run python -m experiments.replication.transfer_correction
uv run python -m experiments.replication.rerun
```

The second command verifies both versions of the transfer intervals. The first check covers the [four primary estimates](results/comparisons.csv), [reference checks](results/teacher_checks.csv) and [decisions](results/decision.json). Two supplemental analyses were specified during collection, before inspecting the outcomes. The [transfer analysis](transfer.md) uses the earlier students and merges as references on identical prompts. The [unchanged-model check](rerun.md) compares separate GPU runs of the same 9B parent on identical prompts, with four draws per prompt in each run. Neither alters the primary decisions.

## Run a fresh acquisition

From the repository root preview the 30 configurations, count and schedule digest without fetching any weights.

```sh
uv sync
uv run python -m experiments.replication
```

For a new acquisition, use an 80 GB NVIDIA accelerator, Python 3.12, vLLM 0.22.0, Transformers 5.9.0 and tokenizers 0.22.2. Allow 420 GB of disk for weights and working space. The 24 public checkpoints have approximately 260 GB of files. Each temporary merge is generated locally and discarded after use. Run the following command in that environment.

```sh
python -m experiments.replication --run
```

This command starts inference, never a GPU rental. It does not upload results. It validates complete jobs before resuming and stores responses under the ignored `runs/dn-rewrite-v1/` directory. Pass `--out` with a different parent folder to start a separate acquisition. Use `--verify` to check the local files without loading model weights. If more than one study is run, this acquisition is independent of the original five and needs no earlier raw records.

## Regenerate the numerical files

The following commands read new local outputs in the default folder and replace the primary summaries. Use a separate working copy to preserve the published files.

```sh
uv run python -m experiments.replication --verify
uv run python -m experiments.replication.aggregate
uv run python -m experiments.replication.analysis --write
uv run python -m experiments.replication --check
```

Regenerating the supplemental inputs from scratch also requires local replies and matching numerical manifests from the [first opening study](../evidence/routing/). With both studies in their default folders, run

```sh
uv run python -m experiments.replication.transfer --export --write
uv run python -m experiments.replication.transfer_correction --write
uv run python -m experiments.replication.rerun --export --write
```

The [transfer](results/transfer.csv) and [unchanged-parent](results/rerun.csv) estimates can also be recomputed from the published per-prompt scores using the offline commands above. The numerical files omit the underlying text.

## Interpretation

Each model receives 4,608 new requests and 1,152 earlier prompts under new seeds. Topics, tasks, instruction content, placement, draws and checkpoints remain paired across analyses. The new set supplies all four primary comparisons. The earlier panel is descriptive. Tracking style agreement is separate from grading a solution or checking whether an edit preserved the facts.

- `provenance.json` records hashes and versions. `counts.csv` reports responses, empty replies, replies shorter than 128 normalized characters, cap hits and token totals. Length events can overlap.
- `similarities.csv.gz` gives, for each case, form and task, similarity to every specialist by model size, role and text view, averaged over all draw pairs. The last columns measure average similarity between distinct draws of the candidate, followed by agreement with the assigned specialist relative to the two others on each half of the draws. `teacher_check.csv` compares an assigned specialist with the uniform mixture using disjoint draws. These two files use unscaled units.
- `levels.csv`, `comparisons.csv` and `teacher_checks.csv` use points. `rewrite` is the main relative instruction-teacher score. `adjusted` also subtracts the average preference for that same specialist on the other tasks. `all_tasks` averages each task's preference for its own specialist. `concentration` uses only differences between within-checkpoint similarities. The `q2`, `q4` and `q9` columns hold fixed the target and change which size supplies the specialists. For a pooled row each column fixes one size as the reference across the three target sizes.
- On New, forms 0 and 1 ask for a title. Forms 2 and 3 ask for two sentences. Even numbers put the instruction first. `placement` subtracts last from first. On Repeat both content and placement change together. Blank cells are outside the analysis for that row.
- `low` and `high` suffixes give ordinary paired 95% intervals. The `primary` endpoints give 98.75% intervals for four pooled comparisons. The `passed` flag also checks the sign at every size, in each instruction cell, in both halves of the draws and eligibility of all three teacher sets. `decision.json` gives the joint decisions, the stronger cell-by-cell ordering and a descriptive sign check at 160 updates.
