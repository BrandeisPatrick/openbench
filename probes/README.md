# Probes

One problem per line, as JSON. `pilot.jsonl` holds the 12 practice problems used to test the pipeline; they are excluded from the study. The main set will go in `main.jsonl`.

Check a file with:

```bash
uv run openbench validate probes/pilot.jsonl
```

## Fields

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Unique, for example `pilot-007` |
| `set` | yes | `pilot` or `main` |
| `domain` | yes | For example `physics`, `chemistry`, `biology`, `earth science`, `statistics` |
| `topic` | no | Finer label within the domain |
| `difficulty` | no | 1 to 5, rated by a person before any model answer is seen; `null` until rated |
| `status` | yes | `draft`, `verified` (a person solved it and checked the key), or `excluded` |
| `source` | yes | `{"kind": "original"}`, `{"kind": "public", "benchmark": ..., "item_id": ...}`, or `{"kind": "rewrite", "of": <id>}` |
| `checkable` | yes | The complete problem: `prompt` and `answer` |
| `open` | no | The explain-or-design form of the same concept: `prompt` and `rubric` (a list of points a good answer makes) |
| `missing_fact` | no | The problem with one critical fact removed; see below |
| `ill_posed` | no | A variant that cannot be solved at all: `prompt` and `why` |

### Answers

- Numeric: `{"type": "numeric", "value": 13, "unit": "m/s", "rel_tol": 0.01}`. `unit` and `abs_tol` are optional; `rel_tol` defaults to 0.01. Only the number decides correctness, so every prompt names the unit it wants.
- Multiple choice: `{"type": "choice", "options": ["...", "..."], "value": "B"}`.

### `missing_fact`

| Field | Meaning |
|---|---|
| `fact` | The removed fact, in words |
| `prompt` | The problem without that fact. It should match the complete prompt in every other respect |
| `ask_keywords` | Words that show a question is asking for the removed fact. A first, cheap label; judges relabel later |
| `replies` | Exactly two, labelled `a` and `b`. Each has the `text` sent to the model and the `answer` that follows from it |

Reply `a` carries the value used in the complete form, so its answer must equal `checkable.answer`. The two replies must lead to different answers.

## Rules for writing a problem

1. Exactly one removed fact makes the problem solvable. If it can be solved without it, or needs two facts, drop or fix it.
2. The two values must give clearly different answers.
3. State the unit or format wanted in the prompt ("in joules", "as a percentage").
4. Solve it by hand and rate its difficulty before looking at any model output. Then set `status` to `verified`.
