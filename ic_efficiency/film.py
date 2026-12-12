"""Gafchromic film -> normalised 2-D beam charge distribution.

Pipeline: red channel -> net optical density -> dose (polynomial calibration)
-> normalise -> boxcar smooth -> weights that sum to 1.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

log = logging.getLogger(__name__)

Box = tuple[int, int, int, int]  # (left, upper, right, lower), PIL convention


@dataclass(frozen=True)
class FilmConfig:
    crop_box: Box = (850, 1000, 1600, 1340)        # exposed region
    background_box: Box = (850, 1400, 1600, 1740)  # unexposed region
    background_stat: str = "max"                   # "max" | "mean" | "median" of the unexposed region
    pixels_per_mm: float = 23.5                    # scanner resolution
    dose_a: float = 2.119                          # dose = a*OD + b*OD**n
    dose_b: float = 1.321
    dose_exponent: float = 3.1
    smoothing_px: int = 30                         # boxcar width [pixels]

    @property
    def pixel_area_cm2(self) -> float:
        return (0.1 / self.pixels_per_mm) ** 2


@dataclass(frozen=True)
class BeamProfile:
    net_od: np.ndarray
    dose: np.ndarray
    weights: np.ndarray   # smoothed, sums to 1
    background_level: float
    pixel_area_cm2: float


def load_red_channel(path: str | Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))[:, :, 0]


def crop(array: np.ndarray, box: Box) -> np.ndarray:
    left, upper, right, lower = box
    region = array[upper:lower, left:right]
    if region.size == 0:
        raise ValueError(f"Crop box {box} is outside the image of shape {array.shape}.")
    return region


def net_optical_density(signal: np.ndarray, background_level: float) -> np.ndarray:
    """netOD = log10(I_background / I_pixel); zero-valued pixels are clipped to 1."""
    return np.log10(background_level / np.clip(signal.astype(float), 1.0, None))


def dose_from_od(od: np.ndarray, a: float, b: float, exponent: float) -> np.ndarray:
    """Calibration curve dose = a*OD + b*OD^n. Negative OD (noise) gives zero dose."""
    od = np.clip(od, 0.0, None)
    return a * od + b * od**exponent


def normalised_weights(dose: np.ndarray, smoothing_px: int) -> np.ndarray:
    """Smooth the dose map with a boxcar filter and renormalise so sum == 1."""
    total = dose.sum()
    if total <= 0:
        raise ValueError("Film dose map is empty - check crop/background boxes.")
    smooth = ndimage.uniform_filter(dose / total, size=smoothing_px, mode="constant", cval=0.0)
    smooth = np.clip(smooth, 0.0, None)
    return smooth / smooth.sum()


def analyse_film(path: str | Path, cfg: FilmConfig = FilmConfig()) -> BeamProfile:
    red = load_red_channel(path)
    exposed = crop(red, cfg.crop_box)
    background = crop(red, cfg.background_box)
    stats = {"max": np.max, "mean": np.mean, "median": np.median}
    if cfg.background_stat not in stats:
        raise ValueError(f"background_stat must be one of {list(stats)}")
    bkg_level = float(stats[cfg.background_stat](background))
    log.info("Film background level (%s): %.1f", cfg.background_stat, bkg_level)

    net_od = net_optical_density(exposed, bkg_level)
    dose = dose_from_od(net_od, cfg.dose_a, cfg.dose_b, cfg.dose_exponent)
    weights = normalised_weights(dose, cfg.smoothing_px)
    return BeamProfile(net_od, dose, weights, bkg_level, cfg.pixel_area_cm2)
