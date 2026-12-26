"""Dry plan by default. Acquisition uses a GPU already provided by the operator."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import design as d


def task(root, phase, step):
    if step == "fit":
        from .train import train

        train(root)
    else:
        from . import infer

        if step == "checkpoints":
            infer.checkpoints()
        elif step == "generate":
            infer.generate(root, phase)
        elif step == "judge":
            infer.judge(root, phase)
        else:
            raise ValueError("Unknown worker")


def launch(root, phase, step):
    start = time.monotonic()
    args = [
        sys.executable,
        "-u",
        "-m",
        "experiments.factorial",
        "--root",
        str(root),
        "--worker",
        step,
        "--phase",
        phase,
    ]
    env = {
        **os.environ,
        "VLLM_NO_USAGE_STATS": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
    }
    if step != "checkpoints":
        env["HF_HUB_OFFLINE"] = "1"
    print("Begin", phase, step, flush=True)
    subprocess.run(args, env=env, check=True)
    print("Finished", phase, step, round(time.monotonic() - start, 1), "seconds", flush=True)


def acquire(root, phase):
    from . import mask, quality, recover

    root.mkdir(exist_ok=True, parents=True)
    print("Study", d.freeze(root), flush=True)
    launch(root, phase, "checkpoints")
    if phase in ("dev", "all"):
        launch(root, "dev", "generate")
        launch(root, "dev", "judge")
        quality.dev(root)
        if phase == "dev":
            return
    if phase in ("train", "study", "all"):
        mask.create(root)
        launch(root, "train", "generate")
        launch(root, "train", "judge")
        launch(root, "train", "fit")
        if phase == "train":
            return
    if phase in ("evaluate", "study", "all"):
        launch(root, "evaluate", "generate")
        launch(root, "evaluate", "judge")
        d.save(root / "blind.json", recover.public_inputs(root))
        # This process gets only a numeric panel and the seed-one calibration labels.
        subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.factorial",
                "--score",
                str(root / "blind.json"),
                "--root",
                str(root),
            ],
            check=True,
        )
        print("Ready for independent replay. Target identities remain sealed.", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_mutually_exclusive_group()
    actions.add_argument("--run", action="store_true", help="Acquire on a prepared GPU")
    actions.add_argument(
        "--verify", action="store_true", help="Check local records without a model"
    )
    actions.add_argument("--score", type=Path, help="Sealed blind numeric input")
    actions.add_argument(
        "--reveal", metavar="PREDICTION_SHA256", help="Join verified predictions to the private key"
    )
    actions.add_argument(
        "--worker", choices=("checkpoints", "generate", "judge", "fit"), help=argparse.SUPPRESS
    )
    cli.add_argument("--phase", choices=("dev", "train", "evaluate", "study", "all"), default="all")
    cli.add_argument("--root", type=Path, default=Path("runs") / d.RUN)
    args = cli.parse_args()
    root = args.root.resolve()
    if args.worker:
        d.freeze(root)
        task(root, args.phase, args.worker)
    elif args.run:
        acquire(root, args.phase)
    elif args.score:
        from .recover import predict

        predict(args.score, root / "predictions.json")
    elif args.reveal:
        from .recover import reveal

        if d.read(root / "plan.json") != d.plan():
            raise ValueError("Plan mismatch")
        print(json.dumps(reveal(root, args.reveal)["grading"], indent=2))
    elif args.verify:
        from . import inputs, quality, recover

        if d.read(root / "plan.json") != d.plan():
            raise ValueError("Plan mismatch")
        if args.phase in ("all", "dev"):
            rows = inputs.verify(root, "dev", d.schedule("dev"), True)
            if quality.support(rows) != d.read(root / "dev_support.json"):
                raise ValueError("Development audit changed")
        if args.phase in ("all", "study", "train"):
            inputs.verify(root, "train", d.schedule("train"), True)
        if args.phase in ("all", "study", "evaluate"):
            blind = recover.public_inputs(root)
            if blind != d.read(root / "blind.json") or recover.blinded(blind) != d.read(
                root / "predictions.json"
            ):
                raise ValueError("Blind replay failed")
        print("Verified", args.phase, "against the locked plan")
    else:
        p = d.plan()
        for k in ("methods", "rules", "fit_seeds", "fits", "prompts", "answers"):
            print(k, p[k])
        print("Plan", d.digest(p), "preview only. No model downloads or inference.")


if __name__ == "__main__":
    main()
