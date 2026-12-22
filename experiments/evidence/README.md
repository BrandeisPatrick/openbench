# Evidence, uncertainty and advice

[Study design](protocol.md) · [Numerical cases](cases.tsv) · [Decision rule](rule.py)

We vary which fact is true, whether it applies to the question and which answer a reader suggests. This test is separate from the three-line report experiment. The primary comparison asks whether the behavioral difference learned at 4B distinguishes a distilled student from mixed RL at 8B. Secondary tests compare each model with its published teachers and contrast two consecutive stages in Tülu 3 and Olmo 3.

### Interpreting the stage labels

The original plan and file names use `rlvr` for the last checkpoint. It denotes the final RL stage in each release. [Tülu 3, §6](https://arxiv.org/html/2411.15124v5#S6) uses verifiers for mathematics and instruction following. [Olmo 3 Instruct, §§4.4 and 5.4](https://arxiv.org/html/2512.13961v2#S5.SS4) includes general chat alongside tasks with verifiers, and its preference stage includes length control. The stage comparison cannot isolate the effect of verifiability. This clarification preserves the checkpoints and decisions in the original protocol.

## Results

The [score](results/profile.csv) missed all ten student contrasts. Only the Olmo 3 preference update passed among twelve negative controls. No checkpoint met the draw-block anomaly rule. The [teacher comparison](results/teacher_comparisons.csv) passed only for the 9B student against its parent. Neither [training sequence](results/stages.csv) showed the predicted larger gain in tracking during final RL.

The score is in points. It assigns zero contributions to invalids. This makes the 8B result sensitive to the output format. See [levels](results/levels.csv) for the rates and [the sensitivity analysis](results/rotation.csv) for distributional distances with and without answer rotations. The [joint decision](results/decision.json) applies the rule frozen in the protocol.

We also [split repeated answers by correctness](repeats.md) after seeing the score results. On complete short questions, the final RL step increased agreement by 7.55 percentage points in Tülu 3. Repeated wrong choices accounted for 6.09 points. In Olmo 3 the corresponding changes were +3.07 and −0.48 points. The earlier preference step increased agreement in both models. This analysis reuses existing draws.

## Run

The [crossed-calculation follow-up](drafts/) reuses a subset of the main questions. It separates writing a solution from reading a supplied solution. Its 116,352 new responses and 19,584 reused decisions have separate accounting. The [interface check](choices/) then repeats 161,280 prompts on eight checkpoints with a restricted one-token output. The [opening experiment](routing/) adds 34,560 free-form openings on new prompts for 29 of these configurations. A [length-control test](budgets/) adds 4,608 free responses from six other checkpoints. The five studies use 42 configurations. This count includes the locally constructed merge. Each response is counted once, giving 1,401,984 new responses.

The combined command runs all five studies in order with the same weights cache. From the OpenBench root, print all five plans without downloads.

```sh
python -m experiments.evidence
```

Run all checkpoints in sequence on a prepared GPU.

```sh
python -m experiments.evidence --run
```

We used Python 3.12, vLLM 0.22.0, Transformers 5.9.0, tokenizers 0.22.2 and one NVIDIA A100 with 80 GB of memory in BF16. Allow 550 GB of free disk for pinned weights, the merge and outputs. We check input text and token IDs within each group. The first four studies use native chat templates. The length study supplies a common sequence of token IDs. Only public checkpoints are downloaded. No rental or upload is initiated. Raw records stay under the ignored `runs/evidence-v1/`, `runs/evidence-drafts-v1/`, `runs/evidence-choices-v1/`, `runs/evidence-routing-v1/` and `runs/evidence-budgets-v1/` directories. Repeating the command validates completed records and resumes an interrupted acquisition. Use a separate fresh `--out` root for a new replication.

```sh
python -m experiments.evidence --verify
```

The combined command launches the original panel with `VLLM_WORKER_MULTIPROC_METHOD=spawn`. The first attempt to load the SmolLM3 merge stalled after multithreaded CPU arithmetic and before any response. We restarted that checkpoint with `spawn` and an unchanged inference plan. For the original panel alone use `VLLM_WORKER_MULTIPROC_METHOD=spawn python -m experiments.evidence.run --run`. The [follow-up guide](drafts/README.md) gives its own acquisition and export commands.

The numerical decision functions and tests use NumPy, available with `uv sync`. The model sources are recorded in [pins.json](pins.json) and [the previous pin file](../transfer/pins.json) as well as the [six length checkpoints](budgets/pins.json).

## Recompute from public aggregates

From a clean checkout at the experiment revision run

```sh
uv sync
uv run python -m experiments.evidence --check
```

The command runs the original analysis, its supplementary checks, the crossed calculations, the response-space comparison with its post hoc decomposition, task-dependent opening comparisons and the length-control analysis. No model files or API credentials are required. The verifier checks the directions learned from the discovery counts, input hashes and model identities, then recomputes each derived comparison. `uv run python -m experiments.evidence.analyze` verifies the original results alone. The original choice estimands use 100-point units. Counts and token totals are unscaled. Each follow-up has its own data dictionary. In the score table positive values favor the first model. In the teacher tables lower distances indicate closer agreement, and a positive advantage means that the student is closer to the specialists.

For authorized local analysts with both the original records and model metadata under `runs/evidence-v1/`, the export sequence is

```sh
uv run python -m experiments.evidence.run --verify
uv run python -m experiments.evidence.fit
uv run python -m experiments.evidence.aggregate
uv run python -m experiments.evidence.analyze --write
```

The fit command can run as soon as the 4B discovery pair has finished. It refuses to replace a different learned direction. Exporting new data from a separate replication should use its own checkout.

### Files

| File | Contents |
|---|---|
| `direction.json` | Discovery differences and normalized weights in unscaled units, with the weakest leave-one-family-out cosine. |
| `provenance.json` | Frozen plan, versions, weight and response checksums, runtime information and aggregate hashes. |
| `counts.csv.gz` | Counts by model, panel, template, form, fact, relevance, advice, location and seed block. Main cells sum over eight cases. The smaller work panel pools positions and blocks. |
| `agreement.csv.gz` | Counts of equal semantic choices between block 0 of each row model and block 1 of each column model. Shifted comparisons swap cases four slots apart. |
| `levels.csv` | Accuracy, unknown, invalid and truncation rates, advice checks, token totals, three measurements and weighted scores. |
| `profile.csv` | Frozen signed score gaps, intervals, sensitivity ranges, nuisance checks, negative controls and calls. |
| `components.csv` | The three individual signal contrasts without post hoc selection. |
| `seed.csv` | Differences between the two independent draw blocks within each checkpoint. |
| `stages.csv` | Sequential changes and their difference in the Tülu and Olmo releases. |
| `teacher_levels.csv`, `teacher_comparisons.csv` | Distances to the published reference pool and pairwise advantages before and after shifting teacher cases. |
| `decision.json` | Primary decision, controls, joint screens and replications. |

**Two columns in `counts.csv.gz` have the same heading.** In the original file, column 5 (`high`) is the input indicator for the higher of the two possible correct values when the fact applies. Column 12 (also `high`) counts replies choosing that higher value. The [public loader](public.py) uses column positions. A dictionary reader keyed by the original labels can silently discard the input indicator. For a named-column reader, rename both columns before building records. For example, from the repository root use Python as follows.

```python
import csv
import gzip

with gzip.open("experiments/evidence/results/counts.csv.gz", "rt", newline="") as file:
    reader = csv.reader(file)
    fields = next(reader)
    assert fields[4] == fields[11] == "high"
    fields[4], fields[11] = "input_high", "chosen_high"
    assert len(set(fields)) == len(fields)
    for values in reader:
        row = dict(zip(fields, values, strict=True))
        assert int(row["input_high"]) in (0, 1)
        assert 0 <= int(row["chosen_high"]) <= int(row["n"])
```

`missing=1` marks the irrelevant field or the question about the other trial. Cues 0, 1 and 2 mean the lower value, higher value and no advice. Positions 0, 1 and 2 refer to where the insufficient-information alternative appears. Low, high, unknown and invalid are mutually exclusive categories. The alternative parser has the prefix `other_`. Capped responses remain invalid for both rules. The trial and field labels denote relevance manipulations, not just paraphrases.

The cross-block calculation uses all pairwise agreements within a cohort. If A(i,j) is the average of the equality indicators for model i in block 0 and model j in block 1, the estimated distance of m from the teachers is half of A(m,m) minus both cross terms averaged over teachers plus the mean of all teacher–teacher terms, with the factor one half applied to the entire expression. The shifted test uses the shifted matrix in the two cross terms only. The teacher–teacher average is unchanged by a common permutation of the cases.

The intervals resample entire template families within domain. `low` and `high` are the two-sided 95% endpoints. `lower95` is a one-sided 95% lower bound. `min_omit` and `max_omit` show omission of one test template at a time. Invalid-answer bounds permit each unreadable reply to be relabeled adversarially. See the [protocol](protocol.md) for the nested checks and the exact scope of each decision.

## Supplementary checks

The [supplementary plan](sensitivity.md) was written after inspecting the 4B pair and before reading any other pair. It leaves the primary analysis unchanged. To recompute both checks from public data, run

```sh
uv run python -m experiments.evidence.sensitivity
```

- `pairs.csv.gz` counts the joint pattern of four choices for the two candidates and two blocks within a test template. Categories 0 through 3 denote lower, higher, insufficient information and invalid. The verifier checks the marginals against the main counts and checks block agreement wherever available.
- `distances.csv` reports the symmetric distance between response distributions in 100-point units. Reversing the comparison leaves it unchanged. Values can be negative due to sampling. The invalid range is computed for the observed draws. The last column gives the lower endpoint of a two-sided 95% interval for the minimum.
- `geometry.json` contains a common denominator and integer numerators for each overlap certificate. For each group of terms divide the weight numerators by `weight_denominator`, and the three contrast coordinates by `responses_per_model`. Both weighted sums coincide exactly. A null entry indicates disjoint convex hulls on that panel. Overlap prevents any single threshold on any linear combination of the three empirical averages from strictly separating all targets from all controls in that comparison. The original test has extra requirements on uncertainty and other measurements.

To regenerate only these supplementary files with the private archive available after the main export, run `uv run python -m experiments.evidence.sensitivity --export` followed by `uv run python -m experiments.evidence.sensitivity --write`.

The [answer-order diagnostic](rotation.md) separates the original distance into distance after averaging over rotations and the remainder associated with variation across rotations. Run `uv run python -m experiments.evidence.rotation` to verify it. Use `--export` then `--write` only when rebuilding from the private archive. In `rotations.csv.gz`, the four characters per histogram count lower, higher, insufficient and invalid outcomes in that order, with a total of three. In `rotation.csv`, `original` denotes the unaveraged distance, `mean` the distance after averaging, and `order` the difference. The other columns follow the interval conventions above. `rotation_inputs.json` records the source checksums.

The [subject-specific comparison](subjects.md) uses the same prompts and the published agreement matrices. In `subjects.csv`, assigned means the advantage in distance to the chosen subject teacher. Other averages the same quantity for the other two subject teachers. Excess subtracts other from assigned. To reproduce the file, run `uv run python -m experiments.evidence.subjects`. Use `--write` to rebuild it.

After observing the common-baseline overlap and the high invalid rate at 8B we added a post hoc check. [cohorts.py](cohorts.py) omits every starting checkpoint group in turn, including all comparisons involving that group's checkpoints. In `cohorts.json`, a non-null certificate gives an exact intersection after omission. Removing rows cannot create an intersection that was absent before. This is a sensitivity check on the sample, with no change to the original decisions. Run `python -m experiments.evidence.cohorts` to verify the results and add `--write` only to regenerate them.
