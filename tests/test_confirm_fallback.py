from experiments.confirm.fallback import flags


def test_skip_only_blocks_that_cannot_be_parsed():
    mark = "\x60" * 3
    function = f"{mark}python\ndef square(n):\n    return n*n\n{mark}"
    invalid = f"{mark}\nvalue:\n{mark}"
    usage = f"{mark}\nsquare(2)\n{mark}"
    for a, b in ((function, invalid), (invalid, function)):
        assert flags(a + "\n" + b) == [2, 0, 2, 1, 1, 1]
    assert flags(function + "\n" + usage) == [2, 0, 2, 2, 1, 0]
    assert flags(usage + "\n" + function) == [2, 0, 2, 2, 0, 1]
    assert flags(function + "\n" + usage + "\n" + invalid) == [3, 0, 3, 2, 1, 0]
    # An empty block has a valid Python syntax tree and fails the function test.
    assert flags(function + "\n" + mark + "\n" + mark) == [2, 0, 2, 2, 1, 0]


def test_alternative_label_interpretation_does_not_touch_code_lines():
    mark = "\x60" * 3
    text = f"{mark} python\nx='{mark} tag'\n{mark}\n{mark}js\nf()\n{mark}"
    assert flags(text) == [2, 1, 1, 1, 0, 0]
    assert flags("no block") == [0, 0, 0, 0, 0, 0]
    assert flags(mark + "python\ndef f(x):return x") == [0, 0, 0, 0, 0, 0]
