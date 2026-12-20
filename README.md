# openbench

Black-box model diffing of post-training: what changes in how a model reasons after a training stage, measured from its answers alone.

We test behavioral signatures on open-weight models whose training recipes are published (Tülu 3, Olmo 3 and others), then apply the ones that hold to six generations of Claude Opus.

**Status (December 2026):** fresh start. The plan is written, the pilot runner and 12 practice problems exist, and no model has been run yet.

## Two studies

- **Does post-training change when a model asks for evidence?** Science problems with one critical fact removed. We measure whether a checkpoint asks for the fact, and whether it uses the answer correctly, before and after RL on verifiable rewards.
- **Four signatures of post-training.** RL on verifiable rewards, rubric rewards, reasoning-length shaping and anti-reward-hacking training should each leave a different trace. Validate on open models, then read the traces across Claude Opus 4.5 to 5.5.

The full design, budget and calendar are in [docs/plan.md](docs/plan.md).

## Layout

| Path | What |
|---|---|
| `docs/plan.md` | Research plan, budget, dates, open decisions |
| `docs/related-work.md` | Prior work and venue facts |
| `docs/models.md`, `configs/models.yaml` | The open-model checkpoints and what is known about each pair |
| `probes/` | Problems, one JSON object per line; format in `probes/README.md` |
| `src/openbench/` | The harness: validate probes, estimate cost, run, summarize, sync data |
| `configs/` | Run configurations; `configs/data.yaml` names the data repository |
| `runs/` | Raw outputs (not committed; stored in the data repository) |
| `manifests/` | One small file per data folder: the data-repository revision it was pushed at and a checksum for every file |

## Quick start

```bash
uv sync
uv run openbench validate probes/pilot.jsonl
uv run openbench estimate --config configs/pilot.yaml
uv run openbench run --config configs/pilot.yaml --run-id pilot-mock
uv run openbench summarize runs/pilot-mock
```

As written, `configs/pilot.yaml` runs the 12 practice problems on mock models and needs no API key or GPU. To run real checkpoints, replace the mock entries with the commented block in that file.

```bash
uv run pytest -q
uv run ruff check .
```

## Data

Code lives here; raw run data lives in a separate dataset repository on Hugging Face, private until the paper is out. A manifest committed here ties each data folder to an exact revision there.

```bash
uv run openbench data status                    # which run folders have a manifest, which are pushed
uv run openbench data push runs/<run-id>        # upload, pin the revision, check the remote
uv run openbench data verify <run-id> --remote  # does the remote hold every file, byte for byte
uv run openbench data pull <run-id>             # download a run at its pinned revision
```

- **The repository id** comes from `--repo`, then `OPENBENCH_DATA_REPO`, then `configs/data.yaml`.
- **Login** is the Hugging Face library's own saved login or `HF_TOKEN`. No command takes a token.
- **`push` refuses a public repository** unless `--allow-public` is given, and refuses folders holding `.env` files or keys.
- **Before deleting a local run,** `uv run openbench data status --remote` must exit 0. Then commit the manifest.

## License

MIT
