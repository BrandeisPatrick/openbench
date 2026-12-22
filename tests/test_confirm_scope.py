import numpy as np
import pytest
from experiments.confirm import scope as q


def test_calls_require_a_matching_identifier():
    good = q.names(q.tree("def convert(x):\n    return x+1"))
    assert q.audit_call(good, q.tree("print(convert(a))")) == (0, 1, 1)
    assert q.audit_call(good, q.tree("convert(a")) == (1, 0, 0)
    for src in ("foo(a)", "x.convert(a)", "# convert(a)", 'print("convert(a)")'):
        assert q.audit_call(good, q.tree(src)) == (0, 0, 0)
    assert q.audit_call(good, q.tree("if ready:\n    convert(a)")) == (0, 1, 0)
    assert not q.names(q.tree("def convert(x):\n    print(x)"))


def test_indicators_distinguish_a_call_from_a_definition():
    fence = "\x60" * 3
    first = f"{fence}python\ndef boxes(n,size):\n    return n//size\n{fence}"
    last = f"{fence}python\nprint(boxes(173,7))\n{fence}"
    text = first + "\nExample\n" + last
    assert q.flags(text, "end_turn")[:11] == [2, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0]
    assert q.flags(last + "\n" + first, "end_turn")[:11] == [2, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1]
    assert q.flags(first, "end_turn")[:11] == [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1]
    assert q.cad(f"{fence}\nx\n{fence}") == ""
    assert q.cad(f"{fence}python\nx") == ""


def test_convolution_uses_equal_topics_and_denominators():
    np.testing.assert_allclose(q.exact(np.repeat([-1, 2, 1, 0], 12), 2), 25)
    a = np.tile([1, -1], 48)
    m, lo, hi = q.exact(a, 4)
    assert lo < 0 < hi and m == 0 and lo == -hi
    assert q.exact(a, 4, 63)[2] > hi
    with pytest.raises(ValueError):
        q.exact(a[:24], 4)
    with pytest.raises(ValueError):
        q.exact(a.astype(float), 1)


def test_tagged_rule_drops_unlabeled_blocks_but_keeps_all_replies():
    f = "\x60" * 3
    first = f"{f}python\ndef cut(n):\n    return n+1\n{f}"
    second = f"{f}\nOutput =\n{f}"
    decision = q.flags(first + "\n" + second, "end_turn")
    assert decision[:9] == [2, 1, 0, 1, 0, 0, 1, 0, 0]
    assert decision[11:] == [1, 1, 0, 1, 1]
    assert q.flags(first + "\n" + first, "end_turn")[11:] == [1, 1, 1, 0, 0]
