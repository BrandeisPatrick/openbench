# Research plan

Last updated 2026-12-18. This plan merges the original brief (2026-12-17), the workshop sprint drawn up on 2026-12-17, and the decision on 2026-12-18 to keep every option open: both studies below stay in scope and share one probe set and one harness.

Venue dates and model retirement dates below were re-checked against the official pages on 2026-12-18; sources are in `docs/related-work.md`. Checkpoint facts are in `docs/models.md`.

## The question

What does post-training change in how a model reasons, and can we tell which kind of post-training was applied from black-box behavior alone?

We first test this on open-weight models whose training recipes are published, where the right answer is known. Only signatures that pass there are applied to Claude Opus 4.5 through 5.5, where the recipes are not public.

## Two studies, one probe set

### Study A: does post-training change when a model asks for evidence?

First paper. Target: How Agents Investigate (HAI) workshop at ICLR 2027, main track (up to 8 pages, double-blind, non-archival), deadline 2027-01-22 AoE, aiming for one of the six orals.

- Each problem has a complete form and a form with one critical fact removed.
- On the incomplete form the model may ask one question. The harness answers with one of two possible values, in two branches of the same conversation, and checks the final answer under each.
- **Primary measure:** change, between two checkpoints, in the rate of useful questions on incomplete problems, adjusted for unnecessary questions on complete problems.
- **Secondary measures:** correct use of the supplied fact under both values; accuracy when all facts are given; agreement between repeated samples.
- **First test:** Tülu 3 8B, DPO → RLVR, with the SFT checkpoint for comparison and a same-model, two-seed control.
- **Replication:** Olmo 3 7B Instruct, DPO → RLVR. The predicted direction and minimum effect are written down before the Olmo results are opened, and the two Olmo checkpoints are analysed without their labels.
- The finding we are testing for, not assuming: post-training raises answer accuracy while changing how the model gathers evidence.

### Study B: four signatures of post-training (the original brief)

Second paper. Target: ICML 2027 workshops (August 5–6, 2027; workshop deadlines not announced yet, working date: draft by May 1).

Each post-training method should leave a behavioral signature:

| Method | Predicted signature |
|---|---|
| RL on verifiable rewards (RLVR) | Gains concentrate on checkable problems; more answer-checking steps; repeated samples converge |
| Rubric or LLM-judge rewards | Gains on open-ended problems; more caveats, headers and coverage |
| Reasoning-length shaping | Thinking tokens track problem difficulty more steeply |
| Anti-reward-hacking training | On ill-posed problems the model says the problem cannot be solved instead of forcing an answer |

- **Phase 1a, open models with known recipes.** Each signature must move the predicted way on its pair, beyond seed noise, and stay flat on the controls. Signatures that fail are dropped or fixed before Phase 2.
- **Phase 1b, archive.** Run the frozen probe set on Claude Opus 4.5 before the end of December, because the model retires on 2027-01-22. The answers are sealed and kept out of metric selection. Opus 4.6 is next: its retirement is listed as "not sooner than February 5, 2027", so its outputs should be collected in January, before the go / no-go, and sealed the same way.
- **Go / no-go**, then **Phase 2:** Opus 4.6, 4.7, 4.8, 5 and 5.5. Match each shift to the version that introduced it and to its system card.

### Why they share everything

One problem yields every form both studies need, and one run on the rented GPU collects all of it.

| Form of a problem | Study A uses it for | Study B uses it for |
|---|---|---|
| Complete, checkable (numeric or multiple choice) | Accuracy with all facts; unnecessary questions | RLVR signature; sample convergence; length vs difficulty |
| One fact removed, question allowed | Useful questions; use of the supplied fact | — |
| One fact removed, no instruction about asking | Baseline tendency to ask or to guess | Anti-reward-hacking signature (refuse or flag vs force an answer) |
| Open (explain or design), judged against a rubric | — | Rubric-reward signature |
| Public benchmark item next to a reworded clone | — | Separates real skill from benchmark familiarity |

## Probe set

- **Main set:** about 150 science problems, each with a checkable form, an open form of the same concept, and a removed-fact form with two possible values that give different answers.
- **Benchmark pairs:** 15 public benchmark items and 15 rewrites of them.
- **Pilot set:** 12 practice problems in `probes/pilot.jsonl`, used only to test the pipeline and settle the protocol. They are excluded from the study.
- Every main problem is solved by hand and given a difficulty rating before any model answer is seen. A problem is dropped if it can be solved without the removed fact, or if both values give the same answer.
- The set is frozen (file hash recorded) before the Opus 4.5 archive and before any open-model run.

File format and rules: `probes/README.md`.

## Open-model pairs (Phase 1a)

| Pair | Known change | Predicted signature | Role |
|---|---|---|---|
| Tülu 3 8B, SFT → DPO | Preference tuning | Style and open-form gains, flat checkable accuracy | Secondary |
| Tülu 3 8B, DPO → RLVR | RL on verifiable rewards | Checkable-form gains, sample convergence | Primary for both studies |
| Olmo 3 7B Instruct, DPO → RLVR | RL on verifiable rewards | Same direction as Tülu | Blinded replication (Study A) |
| Olmo 3 7B, base → RL-Zero math/code | RL from the base model | Answer-checking rises in-domain | Secondary |
| Olmo 3 32B Think → Olmo 3.1 | About 21 more days of RL | Same as RLVR, smaller effect | Secondary |
| L1 vs its base | Length-controlled RL | Steeper length-difficulty slope | Secondary |
| Qwen2.5-Math → R1-Distill | Distillation, no RL | Gains without the RL convergence pattern | Negative control |
| Same model, two seeds | Nothing | No change | False-alarm control |

Every checkpoint in this table is public and ungated (checked on Hugging Face on 2026-12-18). The exact repositories, pinned revisions and what else changed between the two sides of each pair are in `docs/models.md` and `configs/models.yaml`. That check found five things that affect the design:

- **The SFT → DPO prediction is already contradicted.** The model cards report large gains on checkable math at the DPO stage for both Tülu 3 (MATH 31.5 → 42.0) and Olmo 3 Instruct (MATH 65.1 → 79.6), so "flat checkable accuracy" cannot be the prediction for that pair.
- **The Olmo replication is not a strict one.** Tülu 3 used PPO with a KL penalty on about 30K verifiable prompts; Olmo 3 Instruct used a GRPO-style method on about 172K prompts that include LLM-judged chat. Tülu 3 → Tülu 3.1 (same DPO parent and data, only the RL algorithm changed) is the closer comparison and is added as a pair.
- **L1 was trained from DeepScaleR-1.5B-Preview**, not from R1-Distill directly. DeepScaleR is the "before" model for that pair.
- **The 32B models barely fit on one H100** (64.5 GB of weights in bf16). They run last, one at a time, with a short context.
- **Intermediate RL checkpoints are public** as step branches for Tülu 3, Tülu 3.1, Olmo 3 Instruct, RL-Zero and the 32B Think models. That allows a dose-response check: a real signature should grow with RL steps.

**Decision rule.** A signature counts as present on a pair when the paired 95% interval of the difference (resampling whole problems) lies beyond the difference seen in the same-model seed control.

## Infrastructure

- **Harness:** `openbench` Python package in this repo. It talks to any OpenAI-compatible endpoint, logs every message, token counts, seeds and repeated samples, and can resume an interrupted run.
- **Open models:** vLLM on one rented H100 (RunPod), about 15 checkpoints in about 10 hours. One command launches all checkpoints; the pod clones this repo and pushes its results to the data repository (see below).
- **Judges:** GPT and Gemini through OpenRouter label open answers, verification steps and ambiguous first actions. Before the judges are trusted, 200 blinded responses are labelled by hand and compared with them.
- **Claude:** Batch API for the Opus 4.5 archive and for Phase 2.

### Where things are stored

Decided on 2026-12-19: code and data live in two places.

| Place | What goes there |
|---|---|
| GitHub (this repo, public) | Code, configs, docs, the probe format, the pilot problems, and one small manifest per data folder |
| Hugging Face dataset repo `BrandeisPatrick/openbench-data` (private until the paper is out) | Raw model replies from every run, the Opus 4.5 and 4.6 archives, judge labels, cost ledgers, and the main problem set until it is released |
| Nowhere online | Keys and `.env` files |

- **Third-party problem files** go only to a private repo, never a public one.
- **The manifest is the link.** `manifests/<name>.json` records, for each data folder, the data-repo revision it was pushed at and the size and checksum of every file. A result in a paper can then name the exact data it came from, and a local copy is deleted only after the manifest has been checked against the remote.
- **`runs/` stays git-ignored.** Real runs cannot be regenerated once a model retires, so a run counts as safe only when its remote check passes.
- **The pod** needs its own write token, limited to the one data repo, set as a pod secret.
- **Double-blind review.** The data repo shows the account name, so a submission links to an anonymous copy instead.
- **At publication** the dataset is made public and a frozen snapshot gets a DOI (Zenodo).

## Budget

| Item | Estimate | Cap |
|---|---|---|
| RunPod H100, about 10 hours | $30 | |
| Judges through OpenRouter | $10–20 | |
| Opus 4.5 archive, Batch API | about $41 at 3 samples × 3,000 output tokens (4 samples is about $55, over the cap) | $50 |
| Phase 2, Opus 4.6 to 5.5 | $270 | |
| **Total** | **about $370** | **$370** |

No paid call is made without a cost estimate first, and nothing goes over a cap without asking.

## Dates

| Date | What |
|---|---|
| 2026-12-21 | HAI submissions open on OpenReview |
| 2026-12-31 | Probe set frozen; Opus 4.5 archive submitted |
| 2027-01-21 | Study A submitted, one day early |
| 2027-01-22 | HAI deadline, 11:59 pm AoE. Opus 4.5 retires |
| 2027-02-05 | Earliest possible retirement of Opus 4.6 |
| 2027-02-22 | HAI notification |
| 2027-03-12 | HAI camera-ready |
| 2027-04-29 or 30 | HAI workshop, San Francisco |
| 2027-05-01 | Study B draft ready |
| 2027-08-05/06 | ICML 2027 workshops |

HAI requires papers to be primarily human-authored and all AI assistance to be disclosed.

Other outlets, as checked on 2026-12-18:

| Outlet | Deadline | Fit |
|---|---|---|
| Insights from Negative Results @ NAACL | Feb 5, 2027 | Good if the main effect is null or reverses |
| AdaTax @ ICLR ("what breaks when we update models") | Feb 1, 2027, still marked tentative | Best topical fit after HAI; not yet on ICLR's workshop list |
| Responsible Reasoning @ ICLR | Feb 1, 2027, "proposed" | Moderate; unconfirmed |
| CRAFT @ COLING | Jan 22, 2027 | Weak: about training-data curation |
| What LLMs Can(not) Do @ COLING | Feb 15, 2027 | Poor unless a human baseline is added |
| GEM and StyleMatters @ ACL | No deadline published | Possible for Study B |
| BlackboxNLP, Mechanistic Interpretability @ ICML | 2027 editions not confirmed | — |

## Calendar to the first deadline

Pace: 8 hours a day, every day. 36 days from Dec 18 to Jan 22 is 288 hours: 240 planned, 48 in reserve.

| Week | Milestone | Patrick | Claude |
|---|---|---|---|
| Dec 18–24 | Pilot done; first 90 problems verified | Set the primary question. Solve the 12 pilot problems and set pilot pass criteria. Verify problems 1–90 and rate difficulty before seeing model answers | Fresh branch, pilot runner, prior-work map, checkpoint check. Check parsing, seeds, token usage and cost. Check units, keys, alternate valid answers, duplicates and leakage |
| Dec 25–31 | Probes frozen; Opus 4.5 archived | Verify problems 91–150 and the benchmark rewrites. Approve final prompts, scoring rules, exclusions and spending limits. Submit the archive batch only if it fits the cap | Freeze the manifest, estimate cost, build and validate the batch file, reconcile results without reading answers, test a clean resumable pod launch |
| Jan 1–7 | Tülu effect measured; Olmo prediction locked | Check Tülu SFT, DPO and RLVR runs. Hand-label 200 blinded responses. Write down the predicted direction, minimum effect and failure criteria for Olmo | Run all verified pairs and all forms on the pod. Compute rates, accuracy and intervals per problem. Compare judges with the hand labels. Lock the analysis |
| Jan 8–14 | Replication result; main figure | Run the blinded Olmo comparison and record the prediction before labels are revealed. Choose the strongest claim the data supports, including a null | Paired effects, always-ask and never-ask baselines, robustness checks, main figure, trace every number to run logs |
| Jan 15–21 | Paper written, reviewed, submitted | Write the paper. Read it as a skeptical reviewer. Submit through OpenReview | Citation and number checks, page count, anonymity check, reproducibility package |
| Jan 22 | Reserve day | Fix submission problems only | Verify submitted files |

Study B analysis of the same open-model runs, the go / no-go decision and Phase 2 follow after Jan 22.

## Roles

Patrick owns the scientific judgment, the hand labels and the writing. Claude handles engineering, statistics support, literature checks and reproducibility.

## Open decisions

1. **Asking protocol.** The pilot runs two protocols: one that tells the model it may reply `ASK:` or `ANSWER:`, and one with no instruction. Prior work reports that telling a model information may be missing roughly doubles its asking rate, so the no-instruction protocol should probably be the main one and the instructed one a secondary condition. With no instruction, the first action has to be labelled by judges (asks, flags the gap but answers anyway, assumes a value, answers without noticing); the keyword rule in the runner is only a first pass.
2. **Novelty.** AbstentionBench (arXiv 2506.09038) already traces abstention across the Tülu 3 8B training stages and reports that RLVR degrades it. No one was found measuring question-asking across stages, checked by outcome and net of over-asking on complete problems, with use of the supplied fact scored separately. The paper's claim has to be that, not "RL hurts behavior on underspecified problems". See `docs/related-work.md`, "Closest competitors".
3. **Effect size.** Prior work puts the largest behavioral drop at the SFT stage and finds small changes between DPO and RLVR. The primary contrast may be small; the number of problems and samples should be set from the pilot's variance, and SFT → DPO stays as a reported secondary contrast.
4. **Pair choices raised by the checkpoint check** (`docs/models.md`, "Problems and decisions needed"): the new prediction for SFT → DPO; whether Olmo is called a replication or a second, different test; L1 at 1.5B (documented in the paper) or 7B; whether to add the dose-response runs on step checkpoints.
5. **One prompt-formatting rule for all models.** The families differ: Olmo injects a default system prompt, R1-Distill should get none and opens its own think tag, and the RL-Zero math models ignore message roles. The harness needs one rule, and it has to record the exact text each model saw.
6. **Samples per prompt** for the Opus 4.5 archive: 3 fits the $50 cap, 4 does not.
7. **Secondary submissions.** Which of the other outlets, if any, get a paper.
