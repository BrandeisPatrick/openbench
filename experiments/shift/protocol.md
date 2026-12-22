# Does the pattern of change depend on the task?

Frozen before computing these contrasts or requesting any Opus completions. The open analysis is exploratory. We have already seen other scores for these openings, including a descriptive task contrast in within-model similarity. We chose the release boundary before obtaining release outputs. Model names label endpoints, with no knowledge assumed about hidden training.

## Shared cases

Use the 96 [New](../replication/situations.tsv) situations as written. There are 24 per topic. Independently within topic, shuffle case indices using the seed and generator in [design.py](design.py). For the same facts request a solution, reusable Python, or a rewrite. For each task take two specifications and two separate requests per specification. The rewrite specifications ask for a title and question or for two sentences without a heading. This is a deliberate change in output format. Balance all four before/after instruction position pairs within topic. The earlier [Test](../evidence/routing/scenarios.tsv) and Repeat panel share 48 distinct situations with two existing forms. Interpret them separately.

No candidate teacher outputs enter any score. Apply the pre-existing [features](../evidence/routing/features.py) to the first 128 normalized visible characters, including short responses and an empty string if no text is visible. The kernel is the mean of exact prefix agreement at four widths, cosine of normalized text trigrams and cosine of structural trigrams. These features measure surface form. They do not establish ability, correctness, hidden reasoning or the origin of an update.

## Primary measure and contrast

For each situation let x(v,t,s) be the mean feature vector over draws of model v, task t and specification s. The inner product uses the equal-weight kernel above. For an edge v to w form d(t,s) = x(w,t,s) − x(v,t,s) and subtract the mean over tasks separately under each specification, obtaining r(t,s). Compute

    J(v,w) = (50/3) sum_t dot(r(t,0), r(t,1)).
    E(a,b,c,d) = J(b,c) − [J(a,b) + J(c,d)] / 2.

Crossing specifications asks whether the *direction* of the change for a given task recurs under another instruction. An additive change identical across tasks cancels in feature space. Task-dependent stylistic effects can survive. J is symmetric, can be negative and is in similarity units, not percentage correct. A stable jump at the middle edge gives positive excess E. Equal steps in this feature measure cancel. Release dates are not equally spaced. This is a preselected contrast, not a search over break dates.

Also compute E separately for each specification by replacing the two specification means with draws 1 and 2 of that specification. Report J and E without the exact-prefix component, per-task contributions, and estimates leaving each topic out. As a distinct signed diagnostic, compute A(t), mean same-prompt similarity of draws 1 and 2 times 100, averaged over specifications. C = A(rewrite) − [A(solve) + A(code)] / 2. Compute B = (C_c − C_b) − [(C_b − C_a) + (C_d − C_c)] / 2. Report C and B even when inconclusive. These diagnostics cannot replace the primary comparison.

## Calibration before generation

Create four time points from two open checkpoints A and B. A1 and B1 use draws 1–2, A2 and B2 use draws 3–4. Compare A2,A1,B1,B2 (one switch) with A2,B1,A1,B2 (switch every time). The latter has the same unordered middle pair and no unusually large middle step in expectation. In an independent same-weights control use the two acquisitions of Qwen3.5 9B on Repeat. These artificial windows test sensitivity to switches, not generalization across real time or independent training runs.

- Primary calibration uses New with the Qwen3.5 2B, 4B and 9B parent and corresponding Label student after 80 updates. Pool equal sizes at the situation level. Require a positive lower 95% bound for pooled one-switch E, positive point estimates at two or more sizes, and no positive lower 95% bound for pooled alternating E or the identical-checkpoint one-switch E. These are feasibility checks. They do not estimate a false-positive rate. If they fail, report the failure before expanding to paid inference.
- With the same comparisons, check Repeat, Norm vs Label at updates 80 and 160, Mean vs Sum and each merge vs Label at update 80. Mean versus Sum is a true behavioral intervention with no distillation step between them. Check an older project on Test, comparing each MOPD student to the parent, available merges and mixed RL, as well as SFT to DPO and DPO to final RL for Tülu and Olmo. Report every pair with both windows. Treat the latter panels as descriptions, including all unfavorable comparisons.
- No score here is a classifier of training methods. A merge that produces a jump establishes that a jump does not uniquely identify distillation.

## Closed releases and controls

The primary window is Claude Opus 4.7, 4.8, 5 and 5.5. Use the same prompts for 4.5 (historical context only) and 4.6. Low effort everywhere, adaptive thinking from 4.6, disabled at 4.5. Leave sampling defaults untouched. Each request has one user message, no tools, no system prompt and a 512-output-token cap. Use the standard global Anthropic Batch API. Record resolved model ID, visible answer, stop reason and usage. Do not equate billed tokens with hidden thinking. Two calls to the same service need not be statistically independent.

The primary estimate is E. For a **persistent, localized change**, require positive lower bounds for all four contrasts below using Bonferroni-adjusted two-sided intervals across four, plus positive E point estimates for each specification separately, when excluding exact prefixes and after dropping each topic in turn.

1. J(4.8,5) − J(4.7,4.8)
2. J(4.8,5) − J(5,5.5)
3. J(4.8,5) − J(4.6,4.7)
4. J(4.8,5.5) − J(5,5.5), a persistence check against reversion.

A positive mean excess alone is insufficient. If this gate fails, quantify the pattern and identify what failed. Report every adjacent J including 4.5 to 4.6. For 24 fixed situations balanced over topics, repeat 4.8 and 5 with thinking disabled. Compare their J to the adaptive J on precisely those cases. Also compare settings within each model and the symmetric cross-specification inner product between the disabled and adaptive edges in the J units. A positive lower 95% bound for this last comparison supports alignment across these two settings only. This subset cannot test flanking steps under disabled thinking.

## Acquisition and analysis safeguards

The four-case pilot (one case per topic and one per position pair) belongs to both the main study and the disabled subset. Randomly interleave all eight configurations within each phase. Inspect transport, coverage, usage and stops only before continuing. Require complete unique IDs, expected model IDs, no tool calls, at least 90% nonempty visible texts in each pilot setting and costs within the project ceiling. If the service rejects a setting, stop for diagnosis. No retry of a successful ID, no silent settings substitution and no redefinition of the estimator on the basis of observed outcomes. Do not drop capped replies. Tabulate stop reasons, empty and short responses by model and task. Report a sensitivity excluding situations with any empty answer in the four primary releases, and another excluding caps if any complete situations remain. A truncated reply may already have provided 128 visible characters. Interpret the matched subset as selected. No Opus result if the requested comparison is incomplete.

The schedule contains 1,152 requests in each main release and 288 per additional setting, 7,488 in all. The [documented rates](https://platform.claude.com/docs/en/about-claude/pricing) with 400 input tokens reserved per request imply $53.71 including pilot. Check input counts before starting. Reserve spends for unresolved jobs and never resubmit on an uncertain creation response. This phase has a $55 limit. Keep credentials, service IDs and response text out of the public repo.

Use 20,000 ordinary nonparametric bootstrap replicates for all intervals. Resample situations within the four topic strata, retaining all tasks, specifications, draws, endpoints and sizes together. Use NumPy default_rng with seed 22122026, a single array of indices of shape (20000,4,n/4) with within-topic offsets. Use empirical quantiles with linear interpolation at 0.025/k and 1−0.025/k, k=4 for the four release checks, k=1 for pointwise intervals. No additional multiplicity interpretation for diagnostics. The intervals describe sensitivity to sampling these kinds of authored situations, conditional on these checkpoints and calls. They omit service changes, model and training-seed variation.
