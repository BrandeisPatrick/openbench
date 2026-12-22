"""Exercise the orchestration interface without acquiring any responses."""

import subprocess
from unittest.mock import patch

import pytest
from experiments import __main__ as commands


@pytest.mark.parametrize("mode", [[], ["--run"], ["--verify"]])
def test_order_and_output_directory(tmp_path, mode):
    with patch.object(commands.subprocess, "run") as run:
        commands.main([*mode, "--out", str(tmp_path)])
        assert [c.args[0][3] for c in run.call_args_list] == [
            "experiments.evidence",
            "experiments.replication",
        ]
        for c in run.call_args_list:
            assert c.kwargs["check"] is True
            assert c.args[0][4:] == [*mode, "--out", str(tmp_path.resolve())]


def test_nothing_runs_by_default_or_during_public_checks():
    with patch.object(commands.subprocess, "run") as run:
        commands.main([])
        assert all(len(c.args[0]) == 4 for c in run.call_args_list)
        run.reset_mock()
        commands.main(["--check"])
        calls = [c.args[0] for c in run.call_args_list]
        assert {c[3] for c in calls} == {"experiments." + s[0] for s in commands.CHECKS}
        assert all(set(c[4:]) <= {"--check"} for c in calls)
        with pytest.raises(SystemExit):
            commands.main(["--run", "--check"])
        with pytest.raises(SystemExit):
            commands.main(["--out", "runs", "--check"])


def test_stop_on_first_failure():
    fail = subprocess.CalledProcessError(2, "offline check")
    with patch.object(commands.subprocess, "run", side_effect=fail) as run:
        with pytest.raises(subprocess.CalledProcessError):
            commands.main(["--run"])
        assert run.call_count == 1
