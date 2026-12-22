"""No private data, inference or Markdown package is needed for the main suite."""

import numpy as np
import pytest
from experiments.confirm import readers as r
from experiments.delivery import parse


def test_livecodebench_default_selection():
    fence = "\x60" * 3
    text = f"Opening\n{fence}py\na\n{fence}\nText\n{fence}x\nb\n{fence}\n"
    assert r.last_pair(text) == "b"
    assert r.last_pair("no fence") == ""
    assert r.last_pair(fence + "python\nbreak") == ""
    # This rule uses the last two lines containing the marker even when they are unpaired.
    assert r.last_pair(text + "tail\n" + fence) == "tail"
    assert r.last_pair(f"quoted {fence}\na\nend {fence}") == "a"
    assert r.last_pair(f"{fence}\na\n{fence}\n{fence}\nb") == ""
    assert r.last_pair("~~~python\na\n~~~") == ""


def test_equal_distance_and_signed_direction():
    x = np.zeros((1, 4, 2, 6, 2))
    x[:, 0] = 1
    x[:, 1:3, :, -1] = 1
    x[:, 2, :, 1, 0] = 1
    loss, md = r.loss_and_distance(x)
    assert loss.shape == md.shape == (1, 3, 6)
    np.testing.assert_allclose(md[0, :, 0], [100, 0, 0])
    np.testing.assert_allclose(loss[0, :, 0], [100, 0, 0])
    np.testing.assert_allclose(loss[0, :, -1], [0, 0, -100])
    assert loss[0, 1, 1] == -50
    assert r.loss_and_distance(x[..., :1])[1] is None


def test_family_preserves_topics_in_chunks():
    z = np.zeros((96, 18))
    z[:, 0] = np.arange(96) // 24
    z[:, 2] = np.arange(96)
    a = r.adjusted(z, draws=1000, chunk=3)
    b = r.adjusted(z, draws=1000)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(a[0], [1.5, 1.5])
    assert a[2, 0] < 47.5 < a[2, 1]
    with pytest.raises(ValueError):
        r.adjusted(z[:, :-1], 100)
    with pytest.raises(ValueError):
        r.adjusted(z[:-1], 100)


def test_commonmark_and_last_pair_on_synthetic_blocks(monkeypatch):
    class Token:
        type = "fence"
        info = "python"
        content = "def answer(a):\n    return a"

    class FakeParser:
        def parse(self, _):
            return [Token()]

    monkeypatch.setattr(r, "common_parser", FakeParser)
    assert r.flags("", "end_turn") == [0, 0, 1, 0, 0, 0]
    Token.info = "ruby"
    assert not r.commonmark("")
    assert parse.parseable(Token.content)
