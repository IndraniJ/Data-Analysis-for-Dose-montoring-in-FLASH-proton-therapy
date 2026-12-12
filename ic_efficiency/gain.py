"""Chamber gain from the zero-charge limit and effective gap size."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit

from .constants import AIR, AirProperties


@dataclass(frozen=True)
class GainFit:
    gain: float        # intercept at zero charge (no recombination)
    gain_err: float    # 1-sigma from covariance
    slope: float       # decrease of signal/beam-stop with charge (recombination)
    n_points: int


def _line(x, slope, intercept):
    return slope * x + intercept


def fit_gain(
    beam_stop_pc: np.ndarray,
    signal_to_bs: np.ndarray,
    n_points: int | None = 400,
    max_charge_pc: float | None = None,
) -> GainFit:
    """Fit signal/beam-stop = slope*Q + gain on the low-charge pulses.

    As Q -> 0 recombination vanishes, so the intercept is the chamber gain.
    Select the fit window by a charge cut (preferred) or by the first n_points rows.
    """
    x = np.asarray(beam_stop_pc, float)
    y = np.asarray(signal_to_bs, float)
    if max_charge_pc is not None:
        keep = x <= max_charge_pc
        x, y = x[keep], y[keep]
    elif n_points is not None:
        x, y = x[:n_points], y[:n_points]
    if len(x) < 3:
        raise ValueError("Too few points for the gain fit.")
    (slope, intercept), cov = curve_fit(_line, x, y)
    return GainFit(float(intercept), float(np.sqrt(cov[1, 1])), float(slope), len(x))


def gap_from_gain(gain: float, air: AirProperties = AIR) -> float:
    """Effective gap [cm]: gain = S*rho*d / W  ->  d = gain*W / (S*rho)."""
    return gain * air.w_mev / (air.stopping_power * air.density_g_cm3)
