import numpy as np
from experiments.confirm import selection as s


def test_selecting_block_and_closing_fence_are_distinct_changes():
    mark = "\x60" * 3
    function = f"{mark}python\ndef add(a,b):\n    return a+b\n{mark}"
    sample = f"{mark}python\nadd(1,2)\n{mark}"
    assert s.eligible(function) == (1, 1, 1, 0, 1)
    assert s.eligible(function + "\n" + sample) == (2, 1, 0, 0, 1)
    assert s.eligible(sample + "\n" + function) == (2, 0, 1, 0, 1)
    assert s.eligible(function + "\nExample\n" + sample[:-3]) == (1, 1, 1, 1, 0)
    assert s.eligible(function[:-3]) == (0, 0, 0, 0, 0)
    assert s.eligible("") == (0, 0, 0, 0, 0)


def test_selection_resamples_problems_instead_of_replies():
    for n in (48, 96):
        data = np.ones((n, 21))
        data[:, 0] = np.arange(n) // (n // 4)
        stats = s.resample(data, draws=300)
        np.testing.assert_allclose(stats[0], 1.5)
        np.testing.assert_allclose(stats[1:], 1)
