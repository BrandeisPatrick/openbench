# A controlled choice of A, B or C

[Analysis plan](protocol.md) · [Acquisition](run.py) · [Statistics](statistics.py)

The original 8B responses often hit the cap or failed the final-letter rule. This diagnostic asks what happens when the inference interface itself requires a valid choice. It cannot recover a latent answer, reproduce a longer conversation or change the original decision.

The [shared runner](../README.md) executes this study after the original and crossed-draft runs. To verify this panel alone with the public counts, from the OpenBench root run

```sh
uv run python -m experiments.evidence.choices.analyze
```

On a prepared GPU with both original archives, reproduce the acquisition using the first command. Use the remaining commands for the local and public checks. Keep a separate checkout for new results.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.evidence.choices.run --run
python -m experiments.evidence.choices.run --verify
uv run python -m experiments.evidence.choices.analyze --export
uv run python -m experiments.evidence.choices.analyze --write
```

The first constrained 9B job was restarted before it saved any responses. The host exposed more CPU cores than the pod could use, and the worker had over 350 threads. We limited OpenMP and MKL to one thread from that job onward. The combined runner applies the limit to the entire constrained panel. The inference plan and request seeds are unchanged.

We use the [vLLM sampling option](https://docs.vllm.ai/en/v0.22.0/api/vllm/sampling_params/) `allowed_token_ids` to permit exactly the three single-token labels. No logits are requested or recorded. We check that all outputs are one of these labels. The verifier matches each seed, input length and original record. During generation it also reconstructs the full prompt and token-ID hashes, using the server's presented token IDs on the selected prompts and the same tokenizer on excluded prompts. The response space and length differ by design.

## Result and post hoc analysis

On the 96 matched problems the 8B student’s score gap relative to mixed RL changed from −15.13 to −4.66 points. The change of +10.47 points had a paired 95% interval from +3.02 to +14.87. The direction still went against the original prediction. This subset does not repeat the decision rule.

After inspecting the constrained results we repeated the existing [writing and reading decomposition](../drafts/protocol.md) under both interfaces. All four comparisons are in [roles.csv](results/roles.csv). The 8B student gained 15.10 points with its own draft under free responses and 0.43 when forced to choose. The reader contribution fell from +18.01 to +4.95 points. This comparison is exploratory. Recompute it with `uv run python -m experiments.evidence.choices.roles` or add `--write` after a fresh export.

## Paired outputs

- `matched.csv.gz` counts joint choices under the original and restricted interfaces. In `count_i_j`, i is original (0 lower, 1 higher, 2 insufficient, 3 invalid), and j restricted (0, 1 or 2). Each row counts 24 responses per interface across four instances, three rotations and two draw blocks. Answer letters are decoded by value first.
- `provenance.json` checks source and rerun identities, token IDs and file digests against both previous archives.
- `levels.csv` gives the three short-prompt effects, score and invalid rate, then the direct, key, own-draft, matched, swapped and influence measures from the reader experiment. Reader invalids pool all key and draft conditions. The short test here covers only the four-instance subset.
- `contrasts.csv` compares the same models in both modes. The signed score uses left minus right. Influence uses right minus left to match the draft study. Change is restricted minus original within the same pair. Intervals resample templates and refit the original discovery weights for the score. These exploratory contrasts concern eight selected checkpoints.
