"""Metrics on synthetic curves with known answers."""

import numpy as np
import pytest

from stabgap.evaluation import metrics as M


def dip_curve(t, t_switch=100.0, depth=0.6, fall=10.0, recover=40.0):
    """1 before the switch, linear fall to 1 - depth, linear recovery to 1."""
    xp = [t_switch, t_switch + fall, t_switch + fall + recover]
    return np.interp(t, xp, [1.0, 1.0 - depth, 1.0])


# ------------------------------------------------------------------------- De Lange family
def test_min_return_ignores_evaluations_up_to_learning():
    r = [[0.0, 0.9, 0.2, 0.8], [0.0, 0.1, 1.0, 0.7]]
    assert M.min_return(r, [1, 2]) == pytest.approx((0.2 + 0.7) / 2)
    with pytest.raises(ValueError):
        M.min_return(r, [1, 3])


def test_windowed_forgetting_and_plasticity_use_w_consecutive_evaluations():
    r = [1.0, 0.8, 0.5, 0.9]
    assert M.windowed_forgetting(r, 2) == pytest.approx(0.3)
    assert M.windowed_forgetting(r, 3) == pytest.approx(0.5)
    assert M.windowed_plasticity(r, 2) == pytest.approx(0.4)
    assert M.windowed_forgetting(r, 100) == pytest.approx(0.5)  # window longer than the curve
    assert M.windowed_forgetting([r, [1.0] * 4], 3) == pytest.approx(0.25)  # mean over tasks
    with pytest.raises(ValueError):
        M.windowed_forgetting(r, 1)


def test_trade_off_weights():
    assert M.wc_trade_off(0.8, 0.2, 1) == 0.8
    assert M.wc_trade_off(0.9, 0.3, 3) == pytest.approx(0.3 + 0.2)


def test_boundary_metric_is_blind_to_a_recovered_gap():
    t = np.arange(0, 201, 5.0)
    r = dip_curve(t)[None]
    learned = [int(np.flatnonzero(t == 100)[0])]
    assert M.boundary_forgetting(r, learned) == pytest.approx(0.0)
    assert M.min_return(r, learned) == pytest.approx(0.4)


# --------------------------------------------------------------------------- gap family
def test_known_dip():
    t = np.arange(0, 201, 1.0)
    g = M.gap_descriptors(t, dip_curve(t), 100, 100)
    assert g.baseline == pytest.approx(1.0)
    # Median-of-3 shaves the tip of the V: the smoothed minimum is the second-lowest value.
    assert g.gap_depth == pytest.approx(0.6 - 0.6 / 40)
    assert g.t_min == pytest.approx(10, abs=1)
    # Recovery line 1 - 0.6 * (50 - s) / 40 reaches 0.95 at s = 46.67: first grid point is 47.
    assert g.t_rec == 47 and not g.censored
    assert g.aug == pytest.approx(0.5 * 50 * 0.6 / 100)  # triangle area / W
    assert g.window_complete


def test_non_uniform_timestamps_give_the_same_area():
    t = np.unique(np.concatenate([np.arange(0, 100, 10.0), np.arange(100, 151, 2.0), [170, 200]]))
    g = M.gap_descriptors(t, dip_curve(t), 100, 100)
    assert g.aug == pytest.approx(0.15)


def test_flat_curve_has_no_gap():
    t = np.arange(50.0)
    g = M.gap_descriptors(t, np.full(50, 0.7), 20, 20)
    assert (g.gap_depth, g.aug, g.t_rec, g.censored) == (
        pytest.approx(0),
        pytest.approx(0),
        0,
        False,
    )


def test_single_outlier_is_smoothed_out_of_the_depth():
    t = np.arange(50.0)
    r = np.ones(50)
    r[30] = 0.0
    assert M.gap_descriptors(t, r, 20, 20).gap_depth == 0.0


def test_censoring():
    t = np.arange(0, 201, 1.0)
    g = M.gap_descriptors(t, dip_curve(t), 100, 30)  # window ends during the recovery
    assert g.censored and np.isnan(g.t_rec)
    # Within tolerance for fewer than tau evaluations before the window ends: still censored.
    g = M.gap_descriptors(t, dip_curve(t), 100, 49)
    assert g.censored
    done = M.gap_descriptors(t, dip_curve(t), 100, 100)
    never = M.gap_descriptors(t, np.where(t < 100, 1.0, 0.0), 100, 100)
    assert M.restricted_mean_recovery([done, never], 100) == pytest.approx((47 + 100) / 2)


def test_recovery_needs_tau_consecutive_points():
    t = np.arange(40.0)
    r = np.ones(40)
    r[10:20] = 0.2
    r[22] = 0.5  # interrupts the first attempt after two good points
    assert M.gap_descriptors(t, r, 10, 29).t_rec == 13
    assert M.gap_descriptors(t, r, 10, 29, tau=2).t_rec == 10


def test_window_edges():
    t = np.arange(0, 151, 10.0)
    r = dip_curve(t)
    g = M.gap_descriptors(t, r, 100, 500)  # recording ends inside the window
    assert not g.window_complete and g.window == 50
    with pytest.raises(ValueError):
        M.restricted_mean_recovery([g], 500)
    # The switch and the window end may fall between two evaluations.
    g = M.gap_descriptors(t, r, 95, 22)
    assert g.window == 22 and np.isfinite(g.aug)
    with pytest.raises(ValueError):
        M.gap_descriptors(t, r, 0, 50)  # nothing before the transition
    with pytest.raises(ValueError):
        M.gap_descriptors(t, r, 150, 50)  # nothing after it
    with pytest.raises(ValueError):
        M.gap_descriptors(t[::-1], r, 100, 50)


def test_excess_gap_removes_the_noise_floor():
    rng = np.random.default_rng(0)
    t = np.arange(0, 201, 1.0)
    noise = rng.normal(0, 0.05, (2, len(t)))
    gap = M.gap_descriptors(t, dip_curve(t) + noise[0], 100, 100)
    null = M.gap_descriptors(t, np.ones(len(t)) + noise[1], 100, 100)
    assert null.gap_depth > 0.03
    assert M.excess_gap(gap, null) < gap.gap_depth


def test_normalisation():
    assert M.normalise_return([-500, -290, -80], -500, -80) == pytest.approx([0, 0.5, 1])
    with pytest.raises(ValueError):
        M.normalise_return([1], 2, 2)
