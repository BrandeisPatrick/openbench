# Can a model use a calculation without copying a different problem's answer?

This is a separate follow-up to the [choice experiment](../protocol.md). We have seen its 4B mixed RL and MOPD results and the Tülu sequence. We have not scored Olmo, the 8B and 9B pairs, the parent and merge controls or any teacher comparisons. We saw weak evidence tracking when the first models could only choose a letter. Allowing an explanation led to many invalid final choices. This study uses two steps so the calculation and the letter can be measured separately. The entire follow-up is exploratory with respect to the original paper. It cannot rescue a failed test. This document precedes all new inferences.

## Fixed panel

Use the first four instances of each of the 24 test templates, the field form only, with the two sufficient records and no reader suggestion. This keeps both answer-order parities equally frequent and gives 96 familiar problems. Keep both independent draw blocks and all three cyclic rotations. The original direct responses on these exact conditions provide the baseline, with 1,152 per checkpoint. No new direct responses are needed.

Within each Qwen group (4B, 8B, 9B), mixed RL and MOPD write drafts. Both, their parent and each available released merge read them. In Tülu and Olmo each of the three successive checkpoints writes and reads. This gives 12 writers, 17 readers and 40 ordered reader–writer combinations. No SmolLM3 contrast has a matched mixed-RL model.

A writer solves each problem for each record in a fresh conversation without answer options, with a 768-token limit. It receives no answer key or feedback. Each original draft, including a truncated or empty draft, is shown verbatim to every reader in the group. A fresh reader sees either a verified numerical answer from the key, a draft written for the current record, or the same writer's draft for the opposite record of that problem. The writer identity and whether the input matches are hidden. Both draft conditions use the same warning that a calculation could be wrong or refer to different inputs. We ask for a single letter with the original 24-token limit. The two records have different correct answers. The four resulting comparisons use the same underlying items and alternatives.

Use identical inference settings to the original run, fixed shuffled schedules and disjoint request seeds. Check the rendered inputs and token IDs across readers for a given writer, and across writers for the calculation prompt. Generate 4,608 drafts, 19,584 key responses and 92,160 responses with drafts. The total of 116,352 is additional to the 19,584 direct responses reused from the original experiment. All labels refer to the current record. Never select by calculation quality. Retain all requests. Acquire and verify the entire panel before an overall conclusion.

## Measures

Use evidence tracking T in points on complete cases, equal to 100 times the mean of +1 for the right number, −1 for the competing number and zero for insufficient or invalid. Use both original parsers. Key trials check whether a model can select a supplied answer. Matched draft trials test whether it can use written work. A swapped draft can change both the data mentioned and the resulting calculation. The manipulation does not isolate trust, factual accuracy or an internal reasoning mechanism.

For each reader r and writer w, let M(r,w) and X(r,w) be T under the matched and swapped conditions. Define draft influence I(r,w) = [M(r,w) − X(r,w)] / 2. It is 100 if a reader always gives the right number with a matched draft and always gives the other number with a swapped draft. The same text is used with the two opposite queries. For I(r), average across all writers in the reader's group. This keeps the drafts exactly equal across readers. A small effect could mean either resistance to poor advice or failure to use a helpful calculation. Report the two levels separately.

## Primary follow-up comparison

The 4B discovery student was less responsive to a numerical suggestion than mixed RL. Does this also hold for a fallible calculation? Estimate I(mixed RL) − I(MOPD) at 8B. Positive values mean the distilled model is less influenced. Require a one-sided 95% lower endpoint above two points, a positive difference for each writer, answer rotation, draw block and the second parser, and a positive worst-case difference. For the latter let every invalid reader response independently become any choice or remain invalid. The influence of each reader can change by at most 100 times its invalid fraction across both draft conditions.

Apply exactly the same rule to the 4B and 9B pairs and to the five substitutions of parent or merge for student. Any substitution passing is a false alarm. Require all three targets and no false alarms to merit further study. Reuse of questions and checkpoints prevents a claim of independent replication. These decisions do not change the primary study.

## Writing, reading and stage comparisons

Compare the direct, key and own-draft tracking levels, along with invalids and caps. For writer–readers a and b, decompose M(a,a) − M(b,b) into a writing component and a reading component by averaging the two possible paths through the crossed comparison.

- Writing = [M(a,a) − M(a,b) + M(b,a) − M(b,b)] / 2.
- Reading = [M(a,a) − M(b,a) + M(a,b) − M(b,b)] / 2.

Report this symmetric decomposition for MOPD minus mixed RL and the two sequential changes in each of Tülu and Olmo. For each sequence also report the later change minus the earlier change. The decomposition describes the supplied drafts and readers. It is not a causal attribution of differences between training pipelines. We also report how often a normally stopped draft's last decimal number matches the correct integer, alongside the fraction cut off. This diagnostic does not judge whether a solution is sound.

Resample the 24 templates in four equal domain strata using the original 10,000 paired resamples, preserving the dependence from repeated use of a draft. Use the same interval ranks as the original protocol. All secondary intervals are descriptive, conditional on the released models. Expose only counts by template, writer, reader and condition, plus checksums. Keep drafts and responses private.
