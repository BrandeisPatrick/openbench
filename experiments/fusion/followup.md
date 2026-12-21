# Follow-up on restricting visible work

After inspecting the parent and mixed-RL summaries, we added a fourth prompt to the 4B development pilot. This was an exploratory decision. The original three conditions, their primary contrast and their scoring rules remain unchanged. No answers to the new prompt have been generated at the time of this decision.

In the original experiment, footer permits work before a final three-line report and compact allows only the report. A large difference between those prompts could also arise whenever the model must answer directly. The new form, direct, asks for only the existing result line with no report. The question and numeric key stay fixed. The same four pinned models, decoding settings and six draws use distinct request seeds. The added 576 responses are kept separately.

Let P, F, K and D denote accuracy on plain, footer, compact and direct forms. The additional contrasts are P minus D (removing permission to show work without requiring a report), D minus K (adding a report for answer-only prompts), and (P minus F) minus (D minus K) (the interaction on the probability scale). We check instruction compliance, length caps and completion tokens, then resample whole problems as in the original pilot. All comparisons keep noncompliant responses in the denominator. Both short prompts can still elicit extra text. The intervention changes instructions and output length, so these estimates do not identify private reasoning steps.

## Wording sensitivity

After viewing the direct outcomes we identified a possible ambiguity. A direction to end with a separate line might suggest preceding text. In a second post hoc check we replace “End with a separate line containing” with “Your entire response must be a single line containing” and retain all other words, item order, scoring rules and sampling settings. Each of the four 4B checkpoints receives six new draws per problem using disjoint seeds. We report syntax compliance, numerical accuracy and their intersection, including failures to follow the one-line limit. This is a diagnostic of prompt sensitivity on reused items. It cannot serve as independent confirmation.
