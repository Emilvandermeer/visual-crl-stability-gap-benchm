import numpy as np
import pytest

from stabgap.calibration.zero_shot import bootstrap_ci, crossing, dissimilarity, shift_variants


def test_dissimilarity_is_zero_at_reference_one_at_random_and_not_clipped():
    d = dissimilarity(np.array([500.0, 260.0, 20.0, 10.0, 600.0]), 500.0, 20.0)
    assert d[:3] == pytest.approx([0.0, 0.5, 1.0])
    assert d[3] > 1 and d[4] < 0


def test_dissimilarity_with_negative_returns():
    assert dissimilarity(np.array([-80.0, -290.0, -500.0]), -80.0, -500.0) == pytest.approx(
        [0, 0.5, 1]
    )


def test_crossing_interpolates_first_upward_crossing():
    m = [0.0, 0.1, 0.2, 0.3]
    assert crossing(m, [0.0, 0.2, 0.6, 1.0], 0.4) == pytest.approx(0.15)
    assert crossing(m, [0.0, 0.5, 0.1, 0.9], 0.25) == pytest.approx(0.05)  # non-monotone
    assert crossing(m, [0.0, 0.1, 0.2, 0.24], 0.25) is None
    assert crossing(m, [0.0, 0.25, 0.3, 0.4], 0.25) == pytest.approx(0.1)


def test_bootstrap_ci_over_seeds():
    values = np.array([[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]])
    lo, hi = bootstrap_ci(values, 2000)
    assert lo[0] == hi[0] == 0
    assert 1.0 <= lo[1] < 2.0 < hi[1] <= 3.0
    assert np.isnan(bootstrap_ci(values[:1], 100)).all()


@pytest.mark.parametrize("task", ["cartpole", "acrobot", "lunarlander"])
def test_variants(task):
    assert len(shift_variants(task, "pixels")) == 6
    physics = shift_variants(task, "state")
    assert "physics" in physics and len(physics) >= 4
