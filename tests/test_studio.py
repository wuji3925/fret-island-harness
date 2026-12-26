import pytest

from fretisland.session import clock
from fretisland.studio import align, locate


def test_align_with_one_gap():
    result = align([0.05, 0.55, 1.05, 1.55, 2.05, 2.55, 3.55, 4.05], [0.05, 2.05, 4.05], 4200, 4)
    assert result[4] == 2050 and result[8] == 4050
    assert result[6] == 3050
    assert clock(4200, 120, 4, result) == result


def test_unusable_tracking():
    with pytest.raises(ValueError):
        align([], [], 7000, 4)
    with pytest.raises(ValueError):
        align([0.04, 0.08, 0.11], [], 7000, 4)


def test_no_model_autodownload(tmp_path):
    with pytest.raises(ValueError, match="mega"):
        locate(tmp_path)
