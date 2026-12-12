"""Command-line entry point:  python -m ic_efficiency --help"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from . import plotting
from .boag import FreeElectronFraction, beam_averaged_efficiency
from .chi2 import chi_square_windows
from .constants import AIR
from .data import RunSelection, load_measurements
from .errors import efficiency_sigma, noise_stats
from .film import BeamProfile, FilmConfig, analyse_film
from .gain import fit_gain, gap_from_gain
from .uncertainty import DEFAULT_VARIATIONS, ModelSetup, load_variations, systematic_uncertainties

log = logging.getLogger("ic_efficiency")

# Quadrupole / steering settings analysed in the original study.
PRESETS = {
    "q110_q70_sl40": RunSelection("q110_q70_sl40", q1=110, q2=70, sl1=40,
                                  excluded_files=(34, 45, 50, 51, 52)),
    # TODO: the SG notebook excluded files (3, 7) here, the LG notebook (34, 45, 50, 51, 52)
    # - the latter looks copy-pasted. Verify, or override with --exclude.
    "q108_q60_sl30": RunSelection("q108_q60_sl30", q1=108, q2=60, sl1=30,
                                  excluded_files=(3, 7)),
}

# Number of lowest-charge pulses used for the gain fit (as in the original notebooks).
DEFAULT_FIT_POINTS = {"SG": 400, "LG": 300}
# Hardcoded noise values (pC) from the original SG notebook; prefer --noise-*-csv.
NOTEBOOK_SIGMA_PC = {"SG": {"signal": 0.15, "beam_stop": 0.04}}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--film", type=Path, default=Path("data/IC_CYCLO.jpg"))
    p.add_argument("--csv", type=Path, default=Path("data/factory_data.csv"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--setting", choices=PRESETS, default="q110_q70_sl40")
    p.add_argument("--exclude", type=int, nargs="*", default=None,
                   help="File numbers to exclude (overrides the preset)")
    p.add_argument("--chamber", default="IC_CYCLO", help="Column prefix, e.g. IC_CYCLO")
    p.add_argument("--gap", choices=["SG", "LG", "both"], default="both",
                   help="Small gap, large gap, or both (adds a comparison figure)")
    p.add_argument("--background-stat", choices=["max", "mean", "median"], default="max",
                   help="Statistic of the unexposed film region used as OD reference")
    p.add_argument("--fit-points", type=int, default=None,
                   help="First N pulses for the gain fit (default: 400 SG, 300 LG)")
    p.add_argument("--fit-max-charge", type=float, default=None,
                   help="Use pulses with charge <= this (pC) for the gain fit instead")
    p.add_argument("--gap-cm", type=float, default=None,
                   help="Override gap size (default: derived from the fitted gain); one gap only")
    p.add_argument("--weighting", choices=["charge", "unweighted"], default="charge")

    u = p.add_argument_group("uncertainty & chi-square (single gap only)")
    u.add_argument("--uncertainty", action="store_true",
                   help="Add noise error bars, systematic band and chi-square")
    u.add_argument("--noise-sig-csv", type=Path, help="No-beam file for the chamber signal [C]")
    u.add_argument("--noise-sig-column", help="Column in --noise-sig-csv (SG default: IC_CYCLO_SMALL_GAP)")
    u.add_argument("--noise-bs-csv", type=Path, help="No-beam file for the beam stop [C]")
    u.add_argument("--noise-bs-column", default="DEGRADER_BS_MIN")
    u.add_argument("--sigma-sig-pc", type=float, help="Chamber noise sigma [pC] (overrides file)")
    u.add_argument("--sigma-bs-pc", type=float, help="Beam-stop noise sigma [pC] (overrides file)")
    u.add_argument("--variations", type=Path,
                   help="JSON list of systematic variations (see examples/variations.json)")
    u.add_argument("--couple-gap", action="store_true",
                   help="Re-derive the gap from the gain when rho or S are varied")
    u.add_argument("--p-model", choices=["constant", "dose-dependent"], default="constant",
                   help="Free-electron fraction used for the primary model and systematics")
    u.add_argument("--p-base", type=float, default=0.86)
    u.add_argument("--p-cutoff", type=float, default=0.38)
    u.add_argument("--p-slope", type=float, default=-2.5)
    u.add_argument("--p-argument", choices=["dose_proxy", "u"], default="dose_proxy")
    u.add_argument("--chi2-window", type=float, nargs=2, action="append", metavar=("LO", "HI"),
                   help="Charge window in pC for chi-square (repeatable; default 20-70, 10-90, 10-130)")
    u.add_argument("--chi2-free-params", type=int, default=0,
                   help="Fitted parameters to subtract from the degrees of freedom")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def resolve_sigmas(args, gap: str, out_dir: Path) -> tuple[float, float]:
    """Chamber and beam-stop noise sigma [pC]: CLI value > noise file > notebook default."""
    def one(kind, value, csv, column):
        if value is not None:
            return value
        if csv is not None:
            if column is None:
                raise SystemExit(f"--noise-{kind[:3]}-column is required with the {kind} noise file")
            st = noise_stats(csv, column)
            log.info("Noise (%s): mean = %.3g pC, sigma = %.3g pC (n=%d)", kind, st.mean_pc, st.sigma_pc, st.n)
            plotting.save(plotting.plot_noise(st.values_pc, st.mean_pc, st.sigma_pc,
                                              f"No-beam noise: {kind}"), out_dir, f"noise_{kind}")
            return st.sigma_pc
        default = NOTEBOOK_SIGMA_PC.get(gap, {}).get(kind)
        if default is None:
            raise SystemExit(f"No noise level for the {gap} {kind}: give --noise-*-csv or --sigma-*-pc")
        log.warning("Using hardcoded notebook noise for %s %s: %.3g pC", gap, kind, default)
        return default

    sig_col = args.noise_sig_column or ("IC_CYCLO_SMALL_GAP" if gap == "SG" else None)
    return (one("signal", args.sigma_sig_pc, args.noise_sig_csv, sig_col),
            one("beam_stop", args.sigma_bs_pc, args.noise_bs_csv, args.noise_bs_column))


def add_uncertainty(args, sel, profile, gap, df, fit, gap_cm, out_dir) -> dict:
    bs = df["beam_stop_pc"].to_numpy()
    sig_sig, sig_bs = resolve_sigmas(args, gap, out_dir)
    df["measured_sigma"] = efficiency_sigma(df["signal_pc"], df["beam_stop_pc"], sig_sig, sig_bs, fit.gain)

    setup_const = ModelSetup(profile.weights, gap_cm, sel.hv, profile.pixel_area_cm2,
                             weighting=args.weighting, gain=fit.gain if args.couple_gap else None)
    fef = FreeElectronFraction(args.p_base, args.p_cutoff, args.p_slope, args.p_argument)
    setup_pnc = replace(setup_const, p=fef)
    df["model_efficiency_const"] = setup_const.efficiency(bs)
    df["model_efficiency_pnc"] = setup_pnc.efficiency(bs)
    primary = "pnc" if args.p_model == "dose-dependent" else "const"
    df["model_efficiency"] = df[f"model_efficiency_{primary}"]
    df.attrs["primary"] = primary

    variations = load_variations(args.variations) if args.variations else list(DEFAULT_VARIATIONS)
    log.info("Systematic sources: %s", ", ".join(v.name for v in variations))
    sysres = systematic_uncertainties(bs, setup_pnc if primary == "pnc" else setup_const,
                                      variations, nominal=df["model_efficiency"].to_numpy())
    df["sys_lower"], df["sys_upper"] = sysres.lower, sysres.upper
    for name in sysres.up:
        df[f"sys_{name}_up"], df[f"sys_{name}_down"] = sysres.up[name], sysres.down[name]

    windows = [tuple(w) for w in args.chi2_window] if args.chi2_window else [(20, 70), (10, 90), (10, 130)]
    chi = {}
    for label in ("const", "pnc"):
        res = chi_square_windows(bs, df["measured_efficiency"], df[f"model_efficiency_{label}"],
                                 df["measured_sigma"], windows, args.chi2_free_params)
        chi[label] = [r.as_dict() for r in res]
        for r in res:
            log.info("chi2 [%s p] %s pC: chi2 = %.1f, N = %d, reduced = %.2f",
                     label, r.window_pc, r.chi2, r.n, r.reduced)
    return {"sigma_signal_pc": sig_sig, "sigma_beam_stop_pc": sig_bs, "primary_p_model": primary,
            "gain_relative_error": fit.gain_err / fit.gain, "couple_gap": args.couple_gap,
            "systematic_sources": [asdict(v) for v in variations], "chi_square": chi,
            "sources": list(sysres.up)}


def analyse_gap(args, sel: RunSelection, profile: BeamProfile, gap: str, out_dir: Path) -> pd.DataFrame:
    df = load_measurements(args.csv, sel, args.chamber, gap)
    n_points = args.fit_points or DEFAULT_FIT_POINTS[gap]
    fit = fit_gain(df["beam_stop_pc"], df["signal_to_bs"],
                   n_points=n_points, max_charge_pc=args.fit_max_charge)
    gap_cm = args.gap_cm or gap_from_gain(fit.gain, AIR)
    log.info("[%s] gain = %.3f ± %.3f -> gap = %.4f cm", gap, fit.gain, fit.gain_err, gap_cm)

    df["measured_efficiency"] = df["signal_pc"] / (fit.gain * df["beam_stop_pc"])
    out_dir.mkdir(parents=True, exist_ok=True)
    extra, sources = {}, []
    if args.uncertainty:
        extra = add_uncertainty(args, sel, profile, gap, df, fit, gap_cm, out_dir)
        sources = extra["sources"]
    else:
        df["model_efficiency"] = beam_averaged_efficiency(
            df["beam_stop_pc"], profile.weights, gap_cm=gap_cm, voltage_v=sel.hv,
            pixel_area_cm2=profile.pixel_area_cm2, weighting=args.weighting)

    df.to_csv(out_dir / "efficiency.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps({
        "setting": asdict(sel), "gap_type": gap, "gain": fit.gain, "gain_err": fit.gain_err,
        "gap_cm": gap_cm, "fit_points": fit.n_points, "n_pulses": len(df),
        "weighting": args.weighting, "background_stat": args.background_stat, **extra,
    }, indent=2))
    plotting.save(plotting.plot_gain_fit(df, fit, gap), out_dir, "gain_fit")
    plotting.save(plotting.plot_efficiency(
        df, f"{args.chamber} {gap} collection efficiency ({sel.name})"), out_dir, "efficiency")
    if sources:
        plotting.save(plotting.plot_systematics(df, sources, f"{gap} systematic uncertainties"),
                      out_dir, "systematics")
    return df


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s: %(message)s")
    gaps = ["SG", "LG"] if args.gap == "both" else [args.gap]
    if len(gaps) > 1 and (args.gap_cm or args.uncertainty):
        parser.error("--gap-cm and --uncertainty apply to one gap; choose --gap SG or --gap LG")

    sel = PRESETS[args.setting]
    if args.exclude is not None:
        sel = replace(sel, excluded_files=tuple(args.exclude))
    film_cfg = FilmConfig(background_stat=args.background_stat)
    profile = analyse_film(args.film, film_cfg)

    root = args.out / f"{args.chamber}_{sel.name}"
    plotting.save(plotting.plot_film(profile, film_cfg), root, "film_profile")
    plotting.save(plotting.plot_dose_surface(profile), root, "film_dose_3d")

    results = {g: analyse_gap(args, sel, profile, g, root / g) for g in gaps}
    if len(results) > 1:
        plotting.save(plotting.plot_gap_comparison(
            results, f"{args.chamber}: SG vs LG ({sel.name})"), root, "comparison")
    log.info("Results written to %s", root)
    return 0
