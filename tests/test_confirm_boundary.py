"""Guard the two window conventions on invented strings."""

import numpy as np
from experiments.confirm import boundary
from experiments.confirm import design as d
from experiments.confirm import observations as obs


def test_boundary_whitespace():
    assert not boundary.differs("   sample\n  ")
    assert not boundary.differs("x" * 128 + " y")
    assert boundary.differs("x" * 127 + " y")
    assert boundary.differs("a" * 125 + "\n  y")
    assert not boundary.differs("a" * 125 + "\n  ")


def test_distances_change_only_if_the_cut_removes_space():
    i = d.cases(0)[0]
    data = {d.key(c): {"text": f"Reply {c[0]}"} for c in d.cells(0) if c[1] == i}
    fixed = boundary.row(i, data)
    assert fixed[:4] == [i, 0, 0, 0]
    assert fixed[4:] == list(obs.opening_rows(i, data))[-1][2:]
    for flip in (0, 1):
        data[d.key(("47", i, 1, 0, 0, flip))]["text"] = "q" * 127
        data[d.key(("47", i, 1, 0, 1, flip))]["text"] = "q" * 127 + "\nend"
    fixed = boundary.row(i, data)
    assert fixed[:4] == [i, 1, 1, 1]
    assert not np.allclose(
        np.array(fixed[4:], float),
        np.array(list(obs.opening_rows(i, data))[-1][2:], float),
        rtol=0,
        atol=1e-10,
    )
