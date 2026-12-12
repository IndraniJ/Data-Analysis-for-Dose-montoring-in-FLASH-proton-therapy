"""Chi-square comparison between measured and modelled efficiency."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ChiSquare:
    chi2: float
    n: int
    dof: int
    reduced: float
    window_pc: tuple[float, float] | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def chi_square(observed, expected, sigma, n_free_params: int = 0, window=None) -> ChiSquare:
    """chi2 = sum((obs - exp)^2 / sigma^2) over finite points; dof = N - n_free_params."""
    obs, exp = np.asarray(observed, float), np.asarray(expected, float)
    sig = np.broadcast_to(np.asarray(sigma, float), obs.shape)
    ok = np.isfinite(obs) & np.isfinite(exp) & np.isfinite(sig) & (sig > 0)
    n = int(ok.sum())
    chi2 = float(np.sum(((obs[ok] - exp[ok]) / sig[ok]) ** 2))
    dof = max(n - n_free_params, 1)
    return ChiSquare(chi2, n, dof, chi2 / dof, window)


def chi_square_windows(beam_stop_pc, observed, expected, sigma, windows, n_free_params: int = 0):
    """chi2 in charge windows [lo, hi] (pC), selected by value (not by row index)."""
    bs = np.asarray(beam_stop_pc, float)
    sig = np.broadcast_to(np.asarray(sigma, float), bs.shape)
    obs, exp = np.asarray(observed, float), np.asarray(expected, float)
    out = []
    for lo, hi in windows:
        m = (bs >= lo) & (bs <= hi)
        out.append(chi_square(obs[m], exp[m], sig[m], n_free_params, (lo, hi)))
    return out
