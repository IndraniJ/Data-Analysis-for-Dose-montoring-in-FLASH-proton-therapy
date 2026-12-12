import numpy as np
import pytest

from ic_efficiency.boag import FreeElectronFraction
from ic_efficiency.chi2 import chi_square, chi_square_windows
from ic_efficiency.errors import efficiency_sigma
from ic_efficiency.gain import gap_from_gain
from ic_efficiency.uncertainty import ModelSetup, Variation, systematic_uncertainties


def make_setup(**kw):
    w = np.zeros((20, 20)); w[8:12, 8:12] = 1.0
    w /= w.sum()
    base = dict(weights=w, gap_cm=0.0872, voltage_v=500, pixel_area_cm2=1.811e-5)
    base.update(kw)
    return ModelSetup(**base)


BS = np.array([10.0, 100.0, 400.0])


def test_free_electron_fraction_continuous_and_decreasing():
    p = FreeElectronFraction(0.86, 0.38, -2.5)
    assert p(0.38) == pytest.approx(0.86)
    assert p(0.01) == pytest.approx(0.86)
    assert p(0.38 + 1e-9) == pytest.approx(0.86, rel=1e-6)
    x = np.array([0.4, 1, 5, 20])
    assert np.all(np.diff(p(x)) < 0)


def test_efficiency_sigma_formula():
    s = efficiency_sigma(25.0, 2.0, 1.0, 0.1, gain=12.0)
    expected = np.sqrt((1 / 2.0) ** 2 + (25 * 0.1 / 4.0) ** 2) / 12.0
    assert s == pytest.approx(expected)


def test_chi_square_known_value_and_windows():
    c = chi_square([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], 1.0, n_free_params=1)
    assert c.chi2 == pytest.approx(5.0) and c.dof == 2 and c.reduced == pytest.approx(2.5)
    bs = np.array([5.0, 25.0, 50.0, 95.0])
    w = chi_square_windows(bs, [1, 1, 1, 1], [1, 2, 2, 1], 1.0, [(20, 70)])
    assert w[0].n == 2 and w[0].chi2 == pytest.approx(2.0)


def test_larger_pixel_area_means_less_recombination():
    s = make_setup()
    assert np.all(s.perturbed("pixel_area_cm2", 0.1).efficiency(BS) >= s.efficiency(BS))


def test_systematics_nonnegative_and_quadrature():
    s = make_setup()
    v = [Variation("a", "pixel_area_cm2", -0.1, 0.1), Variation("b", "density_g_cm3", -0.01, 0.01)]
    r = systematic_uncertainties(BS, s, v)
    assert (r.total_up >= 0).all() and (r.total_down >= 0).all()
    assert r.total_up == pytest.approx(np.sqrt(r.up["a"] ** 2 + r.up["b"] ** 2))
    assert (r.lower <= r.nominal).all() and (r.upper >= r.nominal).all()


def test_density_variation_sign_flips_when_gap_is_coupled_to_gain():
    gain = 12.1
    fixed = make_setup(gain=None)
    coupled = make_setup(gain=gain, gap_cm=gap_from_gain(gain))
    d_fixed = fixed.perturbed("density_g_cm3", 0.05).efficiency(BS) - fixed.efficiency(BS)
    d_coupled = coupled.perturbed("density_g_cm3", 0.05).efficiency(BS) - coupled.efficiency(BS)
    assert (d_fixed < 0).all()      # more air -> higher charge density -> more recombination
    assert (d_coupled > 0).all()    # gap shrinks as 1/rho, u ~ 1/rho
