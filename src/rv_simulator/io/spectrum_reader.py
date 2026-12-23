"""
Spectrum CSV and manual order-range text file readers.
"""

import numpy as np
import pandas as pd

from .fits_handler import auto_detect_orders_from_fits, read_FTS_fits_auto


def read_spectrum_csv(file_path):
    """Read a synthetic stellar spectrum CSV containing ``wave``/``wavelength`` and ``flux`` columns.

    Returns strictly sorted ``float64`` arrays ``(wave, flux)``.
    """
    data = pd.read_csv(file_path)
    colmap = {str(c).strip().lower(): c for c in data.columns}
    wave_col = colmap.get("wave") or colmap.get("wavelength")
    flux_col = colmap.get("flux")
    if wave_col is None or flux_col is None:
        raise KeyError(
            "CSV must contain 'wave' or 'wavelength', and 'flux' columns. "
            f"Found: {list(data.columns)}"
        )

    wave = np.asarray(data[wave_col].values, dtype=np.float64)
    flux = np.asarray(data[flux_col].values, dtype=np.float64)
    valid = np.isfinite(wave) & np.isfinite(flux)
    wave, flux = wave[valid], flux[valid]

    if wave.size < 2:
        raise ValueError(f"Spectrum CSV '{file_path}' contains fewer than 2 valid data points.")

    if not np.all(np.diff(wave) > 0):
        order = np.argsort(wave)
        wave = wave[order]
        flux = flux[order]
        keep = np.concatenate(([True], np.diff(wave) > 0))
        wave = wave[keep]
        flux = flux[keep]

    return wave, flux


def read_orders_from_file(filename):
    """Read ``(min_wave, max_wave)`` order ranges from a text file.

    Supports one order per line as ``(min, max)`` or ``min, max``. Ignores blank lines and ``#`` comments.
    """
    order_ranges = []
    with open(filename, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("(") and stripped.endswith(")"):
                stripped = stripped[1:-1]
            parts = [p.strip() for p in stripped.split(",")]
            if len(parts) != 2:
                raise ValueError(f"Invalid order range line in '{filename}': {line.strip()!r}")
            a, b = float(parts[0]), float(parts[1])
            if b <= a:
                raise ValueError(f"Order end must exceed start in '{filename}': ({a}, {b})")
            order_ranges.append((a, b))

    if not order_ranges:
        raise ValueError(f"No valid order ranges found in '{filename}'.")
    return order_ranges


__all__ = [
    "read_spectrum_csv",
    "read_orders_from_file",
    "auto_detect_orders_from_fits",
    "read_FTS_fits_auto",
]
