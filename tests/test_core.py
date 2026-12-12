import numpy as np
import pytest

from ic_efficiency.boag import boag_efficiency, p_free_electron
from ic_efficiency.film import dose_from_od, normalised_weights
from ic_efficiency.gain import fit_gain, gap_from_gain


def test_efficiency_is_one_at_zero_u_and_decreases():
    p = p_free_electron(500, 0.0872)
    f = boag_efficiency(np.array([0.0, 1e-6, 0.1, 1.0, 10.0]), p)
    assert f[0] == 1.0
    assert f[1] == pytest.approx(1.0, abs=1e-4)
    assert np.all(np.diff(f) < 0)
    assert np.all((f > 0) & (f <= 1))


def test_weights_sum_to_one():
    rng = np.random.default_rng(0)
    w = normalised_weights(rng.random((100, 120)), smoothing_px=9)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()


def test_negative_od_gives_zero_dose():
    assert dose_from_od(np.array([-0.5, 0.0]), 2.119, 1.321, 3.1).tolist() == [0.0, 0.0]


def test_fit_gain_recovers_intercept():
    x = np.linspace(1, 100, 200)
    y = -0.01 * x + 12.11
    fit = fit_gain(x, y, n_points=None)
    assert fit.gain == pytest.approx(12.11)
    assert fit.slope == pytest.approx(-0.01)


def test_gap_from_gain_matches_original_value():
    assert gap_from_gain(12.11) == pytest.approx(0.0872, rel=5e-3)
