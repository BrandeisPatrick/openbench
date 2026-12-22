# A prospective test of agreement with instruction specialists

[Training project](https://arxiv.org/abs/2609.35347v1) · [Released checkpoints](https://huggingface.co/collections/XINLI1997/dn-mopd) · [Protocol](protocol.md) · [New questions](situations.tsv) · [Model pins](pins.json)

After selecting rewriting in the [earlier study](../evidence/routing/), we specified this test on a third project. We compare label-routed multi-teacher distillation with two weight merges and the parent. We then ask whether a change in the relative weights of the teachers changes the score. The methods share a teacher roster, student initialization, training prompts, seed and number of updates. The intervention rescales more than one domain.

## Run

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

## Numerical analysis

With local outputs in the default folder, build numerical summaries in a separate replication checkout.

```sh
uv run python -m experiments.replication --verify
uv run python -m experiments.replication.aggregate
uv run python -m experiments.replication.analysis --write
uv run python -m experiments.replication --check
```

The last command recomputes summaries and decisions from the released numerical files. It needs no GPU, API credentials or generated text. Use it alone when those files are already present.

## Interpretation

Each model receives 4,608 new requests and 1,152 earlier prompts under new seeds. Topics, tasks, instruction content, placement, draws and checkpoints remain paired across analyses. The new set supplies all four primary comparisons. The earlier panel is descriptive. Tracking style agreement is separate from grading a solution or checking whether an edit preserved the facts.

- `provenance.json` records hashes and versions. `counts.csv` reports responses, empty replies, replies shorter than 128 normalized characters, cap hits and token totals. Length events can overlap.
- `similarities.csv.gz` gives, for each case, form and task, similarity to every specialist by model size, role and text view, averaged over all draw pairs. The last columns measure average similarity between distinct draws of the candidate, followed by agreement with the assigned specialist relative to the two others on each half of the draws. `teacher_check.csv` compares an assigned specialist with the uniform mixture using disjoint draws. These two files use unscaled units.
- `levels.csv`, `comparisons.csv` and `teacher_checks.csv` use points. `rewrite` is the main relative instruction-teacher score. `adjusted` also subtracts the average preference for that same specialist on the other tasks. `all_tasks` averages each task's preference for its own specialist. `concentration` uses only differences between within-checkpoint similarities. The `q2`, `q4` and `q9` columns hold fixed the target and change which size supplies the specialists. For a pooled row each column fixes one size as the reference across the three target sizes.
- On New, forms 0 and 1 ask for a title. Forms 2 and 3 ask for two sentences. Even numbers put the instruction first. `placement` subtracts last from first. On Repeat both content and placement change together. Blank cells are outside the analysis for that row.
- `low` and `high` suffixes give ordinary paired 95% intervals. The `primary` endpoints give 98.75% intervals for four pooled comparisons. The `passed` flag also checks the sign at every size, in each instruction cell, in both halves of the draws and eligibility of all three teacher sets. `decision.json` gives the joint decisions, the stronger cell-by-cell ordering and a descriptive sign check at 160 updates.
