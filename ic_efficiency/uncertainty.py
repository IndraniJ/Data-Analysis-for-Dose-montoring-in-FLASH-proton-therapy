"""Systematic uncertainties from varying model inputs one at a time.

For every input (pixel/beam size, air density, stopping power, gap, free-electron
fraction, ...) the model is re-run with the input shifted down and up. The resulting
change of the efficiency curve gives an upward and a downward uncertainty per pulse, and
independent sources are added in quadrature.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .boag import FreeElectronFraction, beam_averaged_efficiency, p_free_electron
from .constants import AIR, AirProperties
from .gain import gap_from_gain

PARAMS = ("pixel_area_cm2", "density_g_cm3", "stopping_power", "gap_cm", "p")


@dataclass(frozen=True)
class Variation:
    """Shift `param` by (1 + rel_low) and (1 + rel_high) times its nominal value."""

    name: str
    param: str
    rel_low: float
    rel_high: float

    def __post_init__(self):
        if self.param not in PARAMS:
            raise ValueError(f"Unknown parameter '{self.param}'. Choose from {PARAMS}")


# Variations found in the original notebooks. Add your own for S, gap and p via --variations.
DEFAULT_VARIATIONS = (
    # 18e-6 cm^2 -> 16.2e-6 / 19.8e-6: +-10 % on the area per pixel = beam-size/charge-density scale
    Variation("pixel_size", "pixel_area_cm2", -0.10, +0.10),
    # rho 0.001293 -> 0.001286 / 0.0013: about +-0.54 %
    Variation("air_density", "density_g_cm3", -0.0054, +0.0054),
)


def load_variations(path: str | Path) -> list[Variation]:
    """JSON list of {"name", "param", "rel_low", "rel_high"} objects."""
    items = json.loads(Path(path).read_text())
    return [Variation(**{k: v for k, v in it.items() if not k.startswith("_")}) for it in items]


@dataclass(frozen=True, eq=False)
class ModelSetup:
    weights: np.ndarray
    gap_cm: float
    voltage_v: float
    pixel_area_cm2: float
    air: AirProperties = AIR
    p: float | FreeElectronFraction | None = None
    weighting: str = "charge"
    # If set, the gap is re-derived from this gain whenever rho or S is varied
    # (gap = gain*W/(S*rho)). If None, the gap is held fixed (original notebooks).
    gain: float | None = None

    def efficiency(self, beam_stop_pc) -> np.ndarray:
        return beam_averaged_efficiency(
            beam_stop_pc, self.weights, gap_cm=self.gap_cm, voltage_v=self.voltage_v,
            pixel_area_cm2=self.pixel_area_cm2, air=self.air, weighting=self.weighting, p=self.p)

    def perturbed(self, param: str, rel: float) -> "ModelSetup":
        f = 1.0 + rel
        if param == "pixel_area_cm2":
            return replace(self, pixel_area_cm2=self.pixel_area_cm2 * f)
        if param == "gap_cm":
            return replace(self, gap_cm=self.gap_cm * f)
        if param == "p":
            p = p_free_electron(self.voltage_v, self.gap_cm) if self.p is None else self.p
            p = replace(p, base=p.base * f) if isinstance(p, FreeElectronFraction) else p * f
            return replace(self, p=p)
        field = {"density_g_cm3": "density_g_cm3", "stopping_power": "stopping_power"}[param]
        air = replace(self.air, **{field: getattr(self.air, field) * f})
        new = replace(self, air=air)
        if self.gain is not None:
            new = replace(new, gap_cm=gap_from_gain(self.gain, air))
        return new


@dataclass(frozen=True)
class SystematicResult:
    nominal: np.ndarray
    up: dict[str, np.ndarray]      # per source, >= 0
    down: dict[str, np.ndarray]    # per source, >= 0
    total_up: np.ndarray
    total_down: np.ndarray

    @property
    def lower(self) -> np.ndarray:
        return self.nominal - self.total_down

    @property
    def upper(self) -> np.ndarray:
        return self.nominal + self.total_up


def systematic_uncertainties(beam_stop_pc, setup: ModelSetup, variations,
                             nominal: np.ndarray | None = None) -> SystematicResult:
    if nominal is None:
        nominal = setup.efficiency(beam_stop_pc)
    up, down = {}, {}
    for v in variations:
        lo = setup.perturbed(v.param, v.rel_low).efficiency(beam_stop_pc) - nominal
        hi = setup.perturbed(v.param, v.rel_high).efficiency(beam_stop_pc) - nominal
        up[v.name] = np.maximum.reduce([lo, hi, np.zeros_like(nominal)])
        down[v.name] = np.maximum.reduce([-lo, -hi, np.zeros_like(nominal)])
    total_up = np.sqrt(sum(a**2 for a in up.values())) if up else np.zeros_like(nominal)
    total_down = np.sqrt(sum(a**2 for a in down.values())) if down else np.zeros_like(nominal)
    return SystematicResult(nominal, up, down, total_up, total_down)
