# When does a reply deliver a Python function?

## Discovery

The main [release experiment](../shift/protocol.md) used the same 512-token budget for every task. After looking at the responses we found frequent caps and a difference between Opus 4.8 and 5 in whether a code block closes. This motivated a secondary structural measure. It is exploratory on these 96 problems. We retain all 384 code replies per main release and all 96 per extra setting. A closed fence may surround an incomplete function. Conversely, a response can contain a whole function and then be cut off during an explanation.

## Observable measure

Use [parse.py](parse.py) on visible text. The main indicator is whether a candidate Python function can be extracted that Python can parse, with at least one formal parameter and a return statement carrying an expression. Traverse its own scope and ignore returns inside nested functions and classes. Inspect Python or unlabeled closed Markdown blocks and separately test visible function definitions ending at a dedent or at the message boundary. A missing closing fence does not automatically fail. A helper can qualify, an early conditional return can qualify and parser acceptance does not ensure runnable, reusable or correct code. No generated program is run. Count a refusal or an empty message as zero. A stricter alternative requires a qualifying function inside a closed parseable block. Report closure alone, start of a code block, definition markers at 128, 256 and 512 characters, termination and cap rates. No grade is assigned for the model's explanation.

## Prospective check on different problems

Use all 48 earlier [Test](../evidence/routing/scenarios.tsv) problems. These appeared in open calibration and are disjoint from the 96 situations used in the API comparison. They are held out from the Opus analysis that motivated this question. Generalization concerns different authored situations from similar topic groups.

Cross four releases (4.7, 4.8, 5, 5.5) with two token caps (512 and 1,536), two output instructions (standard or code first), both original coding instructions and 48 situations. Use one separate request per cell, totaling 1,536, shuffled together. The standard arm uses the original Test prompt exactly. The intervention adds this sentence to the instruction in either position.

> Start with the Python code itself. Put any explanation after the complete function.

Retain the main study's model IDs, global API, low effort, adaptive thinking, defaults and no system or tool messages. Confirm all IDs and record all stops and billed usage. No missing results, retries of successful requests, hidden traces, or replacement prompts. The reserved amount uses up to 400 input tokens and the full output cap at [Batch prices](https://platform.claude.com/docs/en/about-claude/pricing). Acquisition requires separate authorization for this extension. If the follow-up is absent, only the exploratory discovery is evaluable.

## Decision

Average the two formulations of each situation, keeping each release, instruction and cap matched. Let G be Opus 4.8 minus 5 in percentage points of extracted functions. Report all four G values, even for ties. The three primary comparisons are G(standard,512), its reduction under code first at 512, and its reduction under the standard prompt at 1,536. Report two-sided percentile intervals at 1 − 0.05/3 for these three contrasts using the [situation bootstrap](../shift/protocol.md). Claim replication if the initial gap has positive lower bound. Claim reduction by a given intervention only if both the initial gap and its corresponding reduction have positive lower bounds. Also require the Opus 5 point estimate to improve to describe a reduction as recovery. Remaining differences at the expanded cap or under code first are descriptive, without an equivalence claim. Show each instruction separately, both neighboring releases, and strict extraction, stop and length checks. Resample topics and situations as in the original paired analysis, with 12 situations per topic. No directional claims about a particular training method follow from this comparison.
