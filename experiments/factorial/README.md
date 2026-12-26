# Does AI grading leave a post-training fingerprint?

[Locked design](protocol.md) · [Prompt generator](items.py) · [Learning procedures](train.py) · [Blind decisions](recover.py) · [Weights and tokenizers](pins.json)

The two procedures are controls for each other. The primary question is whether behavior reveals that an AI judge influenced the training reward. In both procedures we compare a program alone, rescue by either grader, and bonus credit that requires a program pass. Both AI rules are hybrids.

## Run

Preview all 12 fits and their generation schedule from the repository root. The default has no model dependency and makes no network calls.

```sh
python -m experiments.factorial
python -m pytest -q tests/test_factorial.py
```

The acquisition command below targets a prepared BF16 GPU with the vLLM 0.22.0 image, Hugging Face access to public weights, and writable storage. It does not create or terminate rental resources. Use a private run folder. Keep credentials, replies, adapters and assignment keys out of version control.

```sh
python -m experiments.factorial --run --phase study
```

Use `--phase dev` for development only, `--phase study` for all fits and blind predictions after the development run, or `--phase train` and `--phase evaluate` for split execution. Complete chunks are authenticated before reuse. For the tiny CPU-only training tests, use a Python 3.12 environment with Torch 2.11, Transformers 5.9 and safetensors, then run `python -m pytest -q tests/test_factorial_train.py`. These tests initialize random miniature networks.

Verify the collected data with `python -m experiments.factorial --verify --phase study`. Replay blind scoring from an isolated copy of the blinded numeric inputs with `python -m experiments.factorial --score PATH_TO_BLIND_JSON --root EMPTY_OUTPUT_DIRECTORY`. Compare the resulting prediction digest with the one recorded before unmasking. Only then supply that digest to `python -m experiments.factorial --reveal PREDICTION_SHA256`. This is procedural blinding. A custodian with access to the entire raw run can read the key.

## Status

The [completed blind test](../grading_results/) produced six abstentions. Requiring a label gives three correct answers out of six on AI involvement, while the nearest example uses the correct learning procedure in all six cases. The [prediction receipt](https://github.com/BrandeisPatrick/openbench/commit/5dcc48452b87587ca32f2a5a8d346c5515d376bb) precedes the label release. The final judgment rule passed the constructed checks and showed false rejections on generated answers. [Development checks and validation](../grading_results/) document the changes made before fitting. The study tests an implemented grader. No decision about the training history of any Claude Opus model follows from this design alone.
