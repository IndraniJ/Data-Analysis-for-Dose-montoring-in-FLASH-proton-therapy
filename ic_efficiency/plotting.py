"""Figures. Every function returns the Figure; `save` writes PNG + PDF."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .film import BeamProfile, FilmConfig
from .gain import GainFit

plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.4})


def save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_film(profile: BeamProfile, cfg: FilmConfig) -> plt.Figure:
    h, w = profile.net_od.shape
    extent = [0, w / cfg.pixels_per_mm, h / cfg.pixels_per_mm, 0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, data, title in zip(
        axes, (profile.net_od, profile.weights), ("Net optical density", "Smoothed charge weights")
    ):
        im = ax.imshow(data, extent=extent)
        ax.set(title=title, xlabel="x (mm)", ylabel="y (mm)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.8)
    return fig


def plot_dose_surface(profile: BeamProfile, stride: int = 10) -> plt.Figure:
    z = profile.dose[::stride, ::stride]
    y, x = np.mgrid[0 : profile.dose.shape[0] : stride, 0 : profile.dose.shape[1] : stride]
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(x, y, z, cmap="jet", linewidth=0)
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    ax.set(xlabel="x (pixels)", ylabel="y (pixels)", zlabel="Relative dose")
    return fig


def plot_gain_fit(df: pd.DataFrame, fit: GainFit, gap_label: str) -> plt.Figure:
    x = df["beam_stop_pc"].to_numpy()[: fit.n_points]
    y = df["signal_to_bs"].to_numpy()[: fit.n_points]
    xs = np.linspace(x.min(), x.max(), 200)
    fig, ax = plt.subplots()
    ax.scatter(x, y, marker="x", label=f"{gap_label}/BS")
    ax.plot(xs, fit.slope * xs + fit.gain, "r",
            label=f"Linear fit: gain = {fit.gain:.2f} ± {fit.gain_err:.2f}")
    ax.set(xlabel="Beam stop charge (pC)", ylabel=f"IC ({gap_label}/BS)",
           title=f"{gap_label} signal ratio and zero-charge fit")
    ax.legend()
    return fig


def plot_efficiency(df: pd.DataFrame, title: str) -> plt.Figure:
    """Measured vs model. Optional columns add noise error bars, a systematic band and
    the dose-dependent-p model: measured_sigma, sys_lower/sys_upper, model_efficiency_pnc."""
    d = df.sort_values("beam_stop_pc")
    x = d["beam_stop_pc"]
    fig, ax = plt.subplots(figsize=(7, 5))
    if "measured_sigma" in d:
        ax.errorbar(x, d["measured_efficiency"], yerr=d["measured_sigma"], fmt=".", color="green",
                    ecolor="k", elinewidth=0.7, label="Measured ± noise", zorder=1)
    else:
        ax.scatter(x, d["measured_efficiency"], marker="x", color="green", label="Measured", zorder=1)
    ax.plot(x, d["model_efficiency"], "r", label="Boag model (film profile)", zorder=3)
    if "sys_lower" in d:
        ax.fill_between(x, d["sys_lower"], d["sys_upper"], color="r", alpha=0.2,
                        label="Systematic uncertainty", zorder=2)
    if "model_efficiency_pnc" in d and "model_efficiency_const" in d:
        other = "model_efficiency_const" if df.attrs.get("primary") == "pnc" else "model_efficiency_pnc"
        ax.plot(x, d[other], "b--", label="Alternative p model", zorder=3)
    ax.set(xlabel="Beam stop (pC)", ylabel="Collection efficiency (f)", title=title)
    ax.legend()
    return fig


def plot_systematics(df: pd.DataFrame, sources: list[str], title: str) -> plt.Figure:
    d = df.sort_values("beam_stop_pc")
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, name in enumerate(sources):
        c = f"C{i}"
        ax.plot(d["beam_stop_pc"], d[f"sys_{name}_up"], color=c, label=name)
        ax.plot(d["beam_stop_pc"], -d[f"sys_{name}_down"], color=c)
    ax.plot(d["beam_stop_pc"], d["sys_upper"] - d["model_efficiency"], "k--", label="total")
    ax.plot(d["beam_stop_pc"], d["sys_lower"] - d["model_efficiency"], "k--")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set(xlabel="Beam stop (pC)", ylabel="Δf (upward / downward)", title=title)
    ax.legend()
    return fig


def plot_noise(values_pc: np.ndarray, mean_pc: float, sigma_pc: float, title: str) -> plt.Figure:
    from scipy.stats import norm

    fig, ax = plt.subplots()
    ax.hist(values_pc, bins=60, density=True, alpha=0.6, color="g")
    xs = np.linspace(values_pc.min(), values_pc.max(), 500)
    ax.plot(xs, norm.pdf(xs, mean_pc, sigma_pc), "k",
            label=f"Gaussian: μ={mean_pc:.3g} pC, σ={sigma_pc:.3g} pC")
    ax.set(xlabel="Charge (pC)", ylabel="Density", title=title)
    ax.legend()
    return fig


def plot_gap_comparison(results: dict[str, pd.DataFrame], title: str) -> plt.Figure:
    """Measured vs model efficiency for several gaps on one axes."""
    colors = {"SG": "tab:green", "LG": "tab:blue"}
    fig, ax = plt.subplots(figsize=(7, 5))
    for gap, df in results.items():
        d = df.sort_values("beam_stop_pc")
        c = colors.get(gap)
        ax.scatter(d["beam_stop_pc"], d["measured_efficiency"], marker="x", color=c,
                   alpha=0.6, label=f"{gap} measured")
        ax.plot(d["beam_stop_pc"], d["model_efficiency"], color=c, label=f"{gap} Boag model")
    ax.set(xlabel="Beam stop (pC)", ylabel="Collection efficiency (f)", title=title)
    ax.legend()
    return fig
