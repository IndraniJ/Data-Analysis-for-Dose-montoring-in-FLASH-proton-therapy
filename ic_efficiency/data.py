"""Loading and selecting per-pulse chamber measurements."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunSelection:
    """Machine settings that identify one measurement campaign."""

    name: str
    q1: int
    q2: int
    sl1: int
    hv: float = 500
    position: int = 0
    excluded_files: tuple[int, ...] = ()


def load_measurements(
    csv_path: str | Path,
    sel: RunSelection,
    chamber: str = "IC_CYCLO",
    gap: str = "SG",
) -> pd.DataFrame:
    """Return the selected pulses with standardised column names.

    Output columns: file_number, beam_stop_pc, signal_pc, signal_to_bs
    """
    cols = {
        "hv": f"{chamber}_HV",
        "pos": "IC_POSITION",
        "q1": "Q1C",
        "q2": "Q2C",
        "sl1": "SL1E",
        "file": "FILE_NUMBER",
        "bs": "BEAM_STOP",
        "sig": f"{chamber}_{gap}",
        "ratio": f"{chamber}_{gap}_TO_BS",
    }
    df = pd.read_csv(csv_path)
    missing = [c for c in cols.values() if c not in df.columns]
    if missing:
        raise KeyError(f"Columns missing from {csv_path}: {missing}")

    mask = (
        (df[cols["hv"]] == sel.hv)
        & (df[cols["pos"]] == sel.position)
        & (df[cols["q1"]] == sel.q1)
        & (df[cols["q2"]] == sel.q2)
        & (df[cols["sl1"]] == sel.sl1)
        & ~df[cols["file"]].isin(sel.excluded_files)
    )
    out = (
        df.loc[mask, [cols["file"], cols["bs"], cols["sig"], cols["ratio"]]]
        .set_axis(["file_number", "beam_stop_pc", "signal_pc", "signal_to_bs"], axis=1)
        .dropna()
        .query("beam_stop_pc > 0")
        .reset_index(drop=True)
    )
    if out.empty:
        raise ValueError(f"No pulses found for setting '{sel.name}' in {csv_path}.")
    log.info("Selected %d pulses for '%s' (%s %s)", len(out), sel.name, chamber, gap)
    return out
