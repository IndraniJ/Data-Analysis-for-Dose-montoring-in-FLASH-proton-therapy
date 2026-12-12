"""Physical constants used by the analysis (single source of truth)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AirProperties:
    """Dry-air properties for the proton energy used in the measurement."""

    w_mev: float = 33.9e-6               # [MeV] mean energy to create one ion pair
    density_g_cm3: float = 1.293e-3      # [g/cm^3] dry air density
    stopping_power: float = 3.646        # [MeV cm^2/g] mass stopping power at 229.5 MeV
    mu_pulsed: float = 2.7902            # [V cm / pC] Boag pulsed-beam recombination constant


AIR = AirProperties()
