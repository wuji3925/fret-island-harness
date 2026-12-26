import numpy as np
import pytest

from fretisland.contact import revise


@pytest.mark.parametrize("missing", [0, 1, 2, 3])
def test_evidence_can_choose_a_partial_brush(missing):
    full = (40, 47, 52, 55, 59, 64)
    strong = full[missing:]
    row = np.zeros(47)
    row[np.array(strong) - 40] = 1.0
    belief = np.ones(len(full)) * 0.97
    belief[:missing] = 0.01
    scores = revise([(full, 1.0)], (full, 0.9), belief, row, row)
    assert max(scores, key=lambda x: x[1])[0] == strong
    assert all(set(notes) <= set(full) for notes, _ in scores)


def test_no_new_voicing_from_weak_context():
    shape = (45, 52, 57, 60, 64)
    zeros = np.zeros(47)
    prior = [(shape, 0.2)]
    assert revise(prior, (shape, 0.92), np.ones(5), zeros, zeros) == prior
    assert revise(prior, (shape, 0.25), np.ones(5), zeros + 1, zeros + 1) == prior
