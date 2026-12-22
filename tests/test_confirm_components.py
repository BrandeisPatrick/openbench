import numpy as np
import pytest
from experiments.confirm import components as c


def test_centering_matches_task_shift():
    # The same update for every task must vanish, even when the two specifications differ.
    assert c.centered(np.ones((3, 3))) == pytest.approx(0)
    m = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    assert c.centered(m) == pytest.approx(100 / 9)
    assert c.centered(-m) == pytest.approx(-100 / 9)


def test_code_products_separate_repetition_from_cross_similarity():
    i = 0
    values = {}
    for part in range(4):
        if i in c.d.cases(part):
            for cell in c.d.cells(part):
                if cell[1] == i:
                    values[c.d.key(cell)] = {"text": "yes" if cell[0] == "47" else "no"}
    coding, tasks = c.products(values, i)
    assert len(coding) == 4 and len(tasks) == 3
    assert all(abs(c.centered(np.array(row[2:], float))) < 1e-9 for row in tasks)
    for row in coding:
        w = np.array(row[3:], float)
        np.testing.assert_allclose(w[:4], 1)
        assert w[4] < 1 and w[5] == w[6] == 1
