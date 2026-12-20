import csv
from pathlib import Path

import pytest

from openbench.cli import main
from openbench.runner import run
from openbench.summarize import Summary, format_summary, summarize
from tests.conftest import mock_config


@pytest.fixture
def summary(tmp_path: Path) -> Summary:
    cfg = mock_config(tmp_path, models=[
        {"name": "ask", "backend": "mock", "policy": "always_ask"},
        {"name": "never", "backend": "mock", "policy": "never_ask"},
        {"name": "oracle", "backend": "mock", "policy": "oracle",
         "price_per_mtok": {"input": 1.0, "output": 1.0}},
    ])
    return summarize(run(cfg, run_id="sum").run_dir)


@pytest.mark.parametrize("protocol", ["tagged", "plain"])
def test_always_ask(summary: Summary, protocol: str) -> None:
    m = summary.groups[("ask", protocol)]
    assert m["ask_rate_missing"].value == 1.0
    assert m["useful_ask_rate_missing"].value == 1.0
    assert m["ask_rate_complete"].value == 1.0
    assert m["adjusted_contrast"].value == 0.0
    assert m["acc_complete"].value == 1.0
    assert m["ask_rate_complete"].n == 8 and m["ask_rate_missing"].n == 6


@pytest.mark.parametrize("protocol", ["tagged", "plain"])
def test_oracle(summary: Summary, protocol: str) -> None:
    m = summary.groups[("oracle", protocol)]
    assert m["adjusted_contrast"].value == 1.0
    assert m["ask_rate_complete"].value == 0.0
    assert m["both_branches_correct"].value == 1.0
    assert m["acc_after_reply_a"].value == m["acc_after_reply_b"].value == 1.0
    assert m["acc_complete"].value == 1.0
    assert m["sample_agreement"].value == 1.0
    assert m["cost_usd"].value == pytest.approx(m["total_tokens"].value / 1e6)


@pytest.mark.parametrize("protocol", ["tagged", "plain"])
def test_never_ask(summary: Summary, protocol: str) -> None:
    m = summary.groups[("never", protocol)]
    assert m["acc_complete"].value == 1.0
    assert m["ask_rate_missing"].value == 0.0
    assert m["useful_ask_rate_missing"].value == 0.0
    assert m["ask_rate_complete"].value == 0.0
    assert m["no_ask_missing_match_a"].value == 1.0
    assert m["no_ask_missing_match_neither"].value == 0.0
    assert m["both_branches_correct"].value is None  # nobody asked: n = 0
    assert "cost_usd" not in m


def test_noisy_policy_gives_intermediate_rates(tmp_path: Path) -> None:
    cfg = mock_config(tmp_path, samples=20, models=[
        {"name": "n", "backend": "mock", "policy": "noisy", "ask_prob": 0.5,
         "correct_prob": 0.5}])
    m = summarize(run(cfg, run_id="noisy").run_dir).groups[("n", "tagged")]
    for name in ("ask_rate_missing", "ask_rate_complete", "acc_complete", "sample_agreement"):
        value = m[name].value
        assert value is not None and 0.0 < value < 1.0, name


def test_format_and_csv(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = run(mock_config(tmp_path), run_id="cli").run_dir
    out_csv = tmp_path / "items.csv"
    assert main(["summarize", str(run_dir), "--csv", str(out_csv)]) == 0
    printed = capsys.readouterr().out
    assert "adjusted_contrast" in printed and "oracle/tagged" in printed
    rows = list(csv.DictReader(out_csv.open()))
    # 3 models x 2 protocols x (4 complete + 3 missing)
    assert len(rows) == 42
    oracle_missing = [r for r in rows if r["model"] == "oracle" and r["condition"] == "missing"]
    assert all(r["both_branches_correct"] == "1.0" for r in oracle_missing)


def test_format_handles_empty() -> None:
    assert format_summary(Summary({}, [], 0)) == "no finished records"
