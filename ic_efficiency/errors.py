"""Measurement noise and error propagation for the measured efficiency."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class NoiseStats:
    mean_pc: float
    sigma_pc: float
    n: int
    values_pc: np.ndarray


def noise_stats(csv_path: str | Path, column: str, to_pc: float = 1e12) -> NoiseStats:
    """Mean and standard deviation of a no-beam (pedestal) measurement.

    Assumes the file stores charge in coulombs (to_pc = 1e12 converts to pC).
    """
    df = pd.read_csv(csv_path)
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not in {csv_path}. Available: {list(df.columns)}")
    v = df[column].dropna().to_numpy(float) * to_pc
    if len(v) < 2:
        raise ValueError(f"Not enough noise samples in {csv_path}:{column}")
    return NoiseStats(float(v.mean()), float(v.std(ddof=1)), len(v), v)


def efficiency_sigma(signal_pc, beam_stop_pc, sigma_signal_pc: float,
                     sigma_beam_stop_pc: float, gain: float):
    """1-sigma error on f = SG / (gain * BS) from noise on SG and BS (gain held fixed).

    R = SG/BS  ->  dR = sqrt( (dSG/BS)^2 + (SG dBS / BS^2)^2 );  df = dR / gain.
    The gain uncertainty is a common scale factor (systematic) and is reported separately.
    """
    sg = np.asarray(signal_pc, float)
    bs = np.asarray(beam_stop_pc, float)
    d_ratio = np.sqrt((sigma_signal_pc / bs) ** 2 + (sg * sigma_beam_stop_pc / bs**2) ** 2)
    return d_ratio / gain
