"""Check the size set and signs of every post hoc comparison."""

import numpy as np
from experiments.weighting import projection as p
from experiments.weighting import sensitivity as s


def test_two_by_two_uses_only_matching_sizes():
    cases = np.zeros((3, len(p.CASES)))
    for j, k in enumerate(p.CASES):
        if k.reference == "other":
            cases[:, j] = 1
        elif k.size == "9B":
            cases[:, j] = 101
        else:
            cases[:, j] = {
                "fixed_label": 12,
                "math_only_label": 3,
                "if_only_label": 7,
                "dn_label": 11,
            }.get(k.contrast, 0)
    actual = s.differences(cases)
    for k, value in {
        "same_minus_other": 40,
        "instructions_minus_math": 4,
        "joint_minus_instructions": 5,
        "joint_minus_math": 9,
        "interaction": 2,
        "dn_minus_instructions": 4,
    }.items():
        np.testing.assert_array_equal(actual.pop(k), np.full(3, value))
    assert not actual
