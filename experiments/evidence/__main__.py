"""Run the frozen acquisitions in sequence on the same prepared GPU."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--run",
        action="store_true",
        help="Run all five panels in order",
    )
    mode.add_argument("--verify", action="store_true", help="Validate all five private runs")
    mode.add_argument("--check", action="store_true", help="Verify public results offline")
    parser.add_argument("--out", type=Path, help="Directory holding the five private run folders")
    args = parser.parse_args()
    cmd = [sys.executable, "-m"]
    if args.check:
        if args.out is not None:
            parser.error("--check reads only public results in the current checkout")
        for module in (
            "analyze",
            "sensitivity",
            "cohorts",
            "rotation",
            "subjects",
            "repeats",
            "drafts.analyze",
            "choices.analyze",
            "choices.roles",
            "routing.analyze",
            "routing.swaps",
            "routing.actions",
            "routing.proxies",
            "routing.reference",
            "budgets.analyze",
            "budgets.wording",
        ):
            subprocess.run([*cmd, "experiments.evidence." + module], check=True)
        return
    extra = ["--run"] if args.run else ["--verify"] if args.verify else []
    if args.out is not None:
        extra.extend(["--out", str(args.out.resolve())])
    for module in ("run", "drafts.run", "choices.run", "routing.run", "budgets.run"):
        # The CPU merge starts Torch threads before vLLM initializes its worker.
        # Forking at that point stalled before the first request on our A100.
        env = None
        if args.run and module == "run":
            env = {**os.environ, "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
        elif args.run and module == "choices.run":
            # Avoid CPU oversubscription during the per-request allowed-token masking.
            env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        subprocess.run([*cmd, "experiments.evidence." + module, *extra], check=True, env=env)


if __name__ == "__main__":
    main()
