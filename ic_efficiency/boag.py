"""Boag pulsed-beam collection-efficiency model.

f = p + ln(1 + u(1 - p)) / u

u : recombination parameter, u = mu * q * d^2 / V   (dimensionless)
p : free-electron term. Either a constant p(V, d) from the parametrisation below,
    or a dose-dependent `FreeElectronFraction` evaluated per pixel.

NOTE: the coefficients in `_t` and `_w` are taken unchanged from the original
analysis. TODO: add the literature reference they come from.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .constants import AIR, AirProperties


def _t(V: float, d: float) -> float:
    return (
        6.269504e-8 * (1 - np.exp(-1.826788e-4 * V / d))
        + 6.444005e-8 * (1 - np.exp(-1.811122e-4 * V / d))
    )


def _w(V: float, d: float) -> float:
    a, b = 1.568094e-4, 4.89435e-3
    e_a, e_b = np.exp(-a * V / d), np.exp(-b * V / d)
    return 5.835353e4 + 2.418197e7 * (
        (1 - e_a) - (3.863959e-3 / b) * (1 + (a * e_b - b * e_a) / (b - a))
    )


def p_free_electron(V: float, d: float) -> float:
    """Constant free-electron term p(V, d); V in volts, d in cm."""
    w, t = _w(V, d), _t(V, d)
    return w * t / d * (1 - np.exp(-d / w / t))


@dataclass(frozen=True)
class FreeElectronFraction:
    """Free-electron fraction that falls with local charge density above a cutoff.

        p(x) = base                                   for x <= cutoff
        p(x) = base * exp( (log10 x - log10 cutoff) / slope )   for x > cutoff   (slope < 0)

    x is either the local recombination parameter `u` or a scaled energy-deposition
    proxy ("dose_proxy" = energy per pixel [J] * proxy_scale), as in the original notebook.
    TODO: document the physical meaning/units of proxy_scale (2.2e12) and cite the source of
    base/cutoff/slope.
    """

    base: float = 0.86
    cutoff: float = 0.38
    slope: float = -2.5
    argument: Literal["dose_proxy", "u"] = "dose_proxy"
    proxy_scale: float = 2.2e12

    def __call__(self, x):
        x = np.maximum(np.asarray(x, float), self.cutoff)
        return self.base * np.exp((np.log10(x) - np.log10(self.cutoff)) / self.slope)


def energy_deposited_j(charge_pc, gap_cm: float, air: AirProperties = AIR):
    """Energy deposited in the gap by `charge_pc` of protons: Q * S * rho * d (=> joules)."""
    return charge_pc * 1e-6 * air.stopping_power * air.density_g_cm3 * gap_cm


def charge_density_pc_cm3(charge_pc, pixel_area_cm2: float, air: AirProperties = AIR):
    """Ion charge density from the proton charge crossing a pixel: Q * S*rho / (A * W)."""
    return charge_pc * air.density_g_cm3 * air.stopping_power / (pixel_area_cm2 * air.w_mev)


def recombination_u(q_pc_cm3, gap_cm: float, voltage_v: float, air: AirProperties = AIR):
    return air.mu_pulsed * q_pc_cm3 * gap_cm**2 / voltage_v


def boag_efficiency(u, p):
    """Boag collection efficiency; f -> 1 as u -> 0 (handled without 0/0). p may be an array."""
    u = np.asarray(u, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = p + np.log1p(u * (1.0 - p)) / u
    return np.where(u > 0, f, 1.0)


def beam_averaged_efficiency(
    beam_stop_pc,
    weights: np.ndarray,
    *,
    gap_cm: float,
    voltage_v: float,
    pixel_area_cm2: float,
    air: AirProperties = AIR,
    weighting: Literal["charge", "unweighted"] = "charge",
    p: float | FreeElectronFraction | None = None,
) -> np.ndarray:
    """Efficiency per pulse, averaged over the film-derived beam profile.

    Each pulse's charge is spread over the pixels with the film weights, the local
    efficiency is evaluated per pixel, then averaged:

    - "charge":     sum_i w_i f_i  (= collected charge / delivered charge; physically correct)
    - "unweighted": plain mean over pixels with non-zero weight (the original notebooks'
                    nanmean) - over-weights low-dose pixels where f ~ 1.

    p=None uses the constant p(V, d); a float fixes p; a FreeElectronFraction makes p
    depend on the local charge density.
    """
    w = np.asarray(weights, float).ravel()
    w = w[w > 0]
    w = w / w.sum()
    if p is None:
        p = p_free_electron(voltage_v, gap_cm)

    out = np.empty(len(beam_stop_pc))
    for i, charge in enumerate(np.asarray(beam_stop_pc, float)):
        pix_charge = charge * w
        u = recombination_u(
            charge_density_pc_cm3(pix_charge, pixel_area_cm2, air), gap_cm, voltage_v, air)
        if isinstance(p, FreeElectronFraction):
            x = u if p.argument == "u" else energy_deposited_j(pix_charge, gap_cm, air) * p.proxy_scale
            p_local = p(x)
        else:
            p_local = p
        f = boag_efficiency(u, p_local)
        out[i] = np.dot(w, f) if weighting == "charge" else f.mean()
    return out
