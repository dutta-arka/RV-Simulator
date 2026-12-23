"""
FITS file handling for VIPER-compatible simulation inputs and outputs.
"""

import os
import warnings

import numpy as np
from astropy.io import fits

from ..utils.constants import (
    DEFAULT_DEC_DEG,
    DEFAULT_EXPTIME,
    DEFAULT_FTS_FILE,
    DEFAULT_RA_HOURS,
    DEFAULT_TEL_ELEV,
    DEFAULT_TEL_LAT,
    DEFAULT_TEL_LON,
    TLS_ORDER_WAVELENGTHS,
)


def _resolve_fts_path(fts_file=None):
    """Locate ``fts_file`` relative to CWD, package root, or ``data/`` directory."""
    target = fts_file or DEFAULT_FTS_FILE
    if os.path.isabs(target) and os.path.exists(target):
        return target

    pkg_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    candidates = [
        target,
        os.path.join(pkg_root, target),
        os.path.join(pkg_root, "data", target),
        os.path.join(os.path.dirname(pkg_root), target),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"FTS file '{target}' not found. Searched: {', '.join(candidates)}"
    )


def infer_fts_format(filename):
    """Infer FTS file format, wavetype, and wavelength unit from a FITS file."""
    path = _resolve_fts_path(filename)
    with fits.open(path, ignore_blank=True, output_verify="silentfix") as hdul:
        hdr = hdul[0].header if len(hdul) > 0 else {}
        wavetype = str(hdr.get("WAVETYPE", hdr.get("wavetype", "wavelength"))).strip().lower()
        unit = str(hdr.get("UNIT", hdr.get("BUNIT", hdr.get("CUNIT1", "angstrom")))).strip().lower()
        data_info = {}

        for hdu in hdul:
            if getattr(hdu, "data", None) is None:
                continue
            if hasattr(hdu.data, "names") and hdu.data.names is not None:
                data_info["format"] = "table"
                data_info["columns"] = list(hdu.data.names)
                lower_names = [n.lower() for n in hdu.data.names]
                if "wave" in lower_names:
                    wcol = hdu.data.names[lower_names.index("wave")]
                    sample = np.asarray(hdu.data[wcol][:10], dtype=np.float64)
                    if sample.size > 0:
                        data_info["wave_range"] = (float(np.nanmin(sample)), float(np.nanmax(sample)))
                break
            if np.ndim(hdu.data) >= 2:
                data_info["format"] = "image"
                data_info["shape"] = tuple(hdu.data.shape)
                break

    if "wave_range" in data_info:
        _, wmax = data_info["wave_range"]
        if wmax < 100.0:
            unit = "micrometer" if wmax < 2.0 else "nm"
        elif wmax > 10000.0:
            wavetype = "wavenumber"
            unit = "cm-1"
        else:
            unit = "angstrom"

    return {"wavetype": wavetype, "unit": unit, "data_info": data_info}


def read_FTS_fits(fts_file=None):
    """Read the default FTS iodine cell spectrum as ``float64`` ``(wave, flux)``."""
    path = _resolve_fts_path(fts_file)
    with fits.open(path, ignore_blank=True, output_verify="silentfix") as hdul:
        for hdu in hdul:
            if getattr(hdu, "columns", None) is not None and hdu.data is not None:
                names = list(hdu.columns.names)
                lower_names = [n.lower() for n in names]
                if "wave" in lower_names and "flux" in lower_names:
                    wcol = names[lower_names.index("wave")]
                    fcol = names[lower_names.index("flux")]
                    wave = np.asarray(hdu.data[wcol], dtype=np.float64)
                    flux = np.asarray(hdu.data[fcol], dtype=np.float64)
                    if wave.size > 1 and wave[0] > wave[-1]:
                        wave = wave[::-1]
                        flux = flux[::-1]
                    return wave, flux
    raise KeyError(f"FTS FITS file '{path}' must contain 'wave' and 'flux' columns.")


def read_FTS_fits_auto(fts_file=None, format_info=None):
    """Read an FTS iodine cell FITS file with automatic wavetype/unit conversion."""
    path = _resolve_fts_path(fts_file)
    fmt = format_info if isinstance(format_info, dict) else infer_fts_format(path)
    wavetype = str(fmt.get("wavetype", "")).lower()
    unit = str(fmt.get("unit", "")).lower()

    with fits.open(path, ignore_blank=True, output_verify="silentfix") as hdul:
        hdr0 = hdul[0].header if len(hdul) > 0 else {}
        if not wavetype:
            wavetype = str(hdr0.get("WAVETYPE", hdr0.get("wavetype", "wavelength"))).lower()
        if not unit:
            unit = str(hdr0.get("UNIT", hdr0.get("BUNIT", hdr0.get("CUNIT1", "angstrom")))).lower()

        wave, flux = None, None
        for hdu in hdul:
            if getattr(hdu, "data", None) is None:
                continue
            if hasattr(hdu.data, "names") and hdu.data.names is not None:
                names = list(hdu.data.names)
                lower_names = [n.lower() for n in names]
                if "wave" in lower_names and "flux" in lower_names:
                    wave = np.asarray(hdu.data[names[lower_names.index("wave")]], dtype=np.float64)
                    flux = np.asarray(hdu.data[names[lower_names.index("flux")]], dtype=np.float64)
                    break

    if wave is None or flux is None:
        raise ValueError(
            f"FTS FITS file '{path}' does not contain a table HDU with 'wave' and 'flux' columns."
        )

    if "wavenumber" in wavetype:
        wave = 1e8 / wave
    elif unit in ("nm", "nanometer", "nanometers"):
        wave = wave * 10.0
    elif unit in ("um", "micrometer", "micrometers", "micron", "microns"):
        wave = wave * 1e4

    if wave.size > 1 and wave[0] > wave[-1]:
        wave = wave[::-1]
        flux = flux[::-1]

    order = np.argsort(wave)
    if not np.all(np.diff(wave) > 0):
        wave = wave[order]
        flux = flux[order]

    return wave.astype(np.float64), flux.astype(np.float64)


def slice_orders(wave, flux, order_ranges=None):
    """Slice a 1D spectrum ``(wave, flux)`` into per-order arrays."""
    if order_ranges is None:
        order_ranges = TLS_ORDER_WAVELENGTHS

    wave = np.asarray(wave, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    wave_orders, flux_orders = [], []
    for start, end in order_ranges:
        mask = (wave >= float(start)) & (wave <= float(end))
        w_cut = wave[mask]
        f_cut = flux[mask]
        if w_cut.size < 2:
            wave_orders.append(np.empty(0, dtype=np.float64))
            flux_orders.append(np.empty(0, dtype=np.float64))
        else:
            wave_orders.append(w_cut)
            flux_orders.append(f_cut)
    return wave_orders, flux_orders


def write_default_fits(
    filename,
    wave_orders,
    flux_orders,
    date_obs,
    ra_hours=DEFAULT_RA_HOURS,
    dec_deg=DEFAULT_DEC_DEG,
    exptime=DEFAULT_EXPTIME,
    tel_lat=DEFAULT_TEL_LAT,
    tel_lon=DEFAULT_TEL_LON,
    tel_elev=DEFAULT_TEL_ELEV,
):
    """Write a VIPER-compatible multi-extension FITS file using ``float64`` (``format='D'``)."""
    hdr = fits.Header()
    hdr.set("DATE-OBS", str(date_obs))
    hdr.set("RA", float(ra_hours), "Right ascension (hours)")
    hdr.set("DEC", float(dec_deg))
    hdr.set("EXP", float(exptime))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fits.card.VerifyWarning)
        hdr.set("TEL GEOELEV", float(tel_elev))
        hdr.set("TEL GEOLAT", float(tel_lat))
        hdr.set("TEL GEOLON", float(tel_lon))

    hdulist = [fits.PrimaryHDU(header=hdr)]
    for idx, (w, f) in enumerate(zip(wave_orders, flux_orders)):
        w_arr = np.asarray(w, dtype=np.float64)
        f_arr = np.asarray(f, dtype=np.float64)
        if w_arr.size == 0 or f_arr.size == 0:
            w_arr = np.array([0.0], dtype=np.float64)
            f_arr = np.array([1.0], dtype=np.float64)
        c1 = fits.Column(name="wave", array=w_arr, format="D")
        c2 = fits.Column(name="flux", array=f_arr, format="D")
        hdu = fits.BinTableHDU.from_columns([c1, c2])
        hdu.name = f"ORDER_{idx}"
        hdulist.append(hdu)

    fits.HDUList(hdulist).writeto(filename, overwrite=True)


def load_original_orders(filename):
    """Load ``(wave_orders, flux_orders)`` from a VIPER-style multi-extension FITS file."""
    wave_orders, flux_orders = [], []
    with fits.open(filename, ignore_blank=True) as hdul:
        for hdu in hdul[1:]:
            if isinstance(hdu, fits.BinTableHDU) and hdu.data is not None:
                cols = [n.lower() for n in hdu.columns.names]
                if "wave" in cols and "flux" in cols:
                    wcol = hdu.columns.names[cols.index("wave")]
                    fcol = hdu.columns.names[cols.index("flux")]
                    wave_orders.append(np.asarray(hdu.data[wcol], dtype=np.float64))
                    flux_orders.append(np.asarray(hdu.data[fcol], dtype=np.float64))
    return wave_orders, flux_orders


def auto_detect_orders_from_fits(filename, fallback_order_wavs=None):
    """Auto-detect ``(min_wave, max_wave)`` order ranges from a FITS file."""
    order_ranges = []
    with fits.open(filename, ignore_blank=True) as hdul:
        primary = hdul[0]
        if (
            primary.data is not None
            and str(primary.header.get("CTYPE1", "")).lower().startswith("multi")
        ):
            return list(fallback_order_wavs or TLS_ORDER_WAVELENGTHS)

        for hdu in hdul[1:]:
            if not isinstance(hdu, fits.BinTableHDU) or hdu.data is None:
                continue
            for col in hdu.columns.names:
                if "wave" in col.lower() or "wl" in col.lower():
                    wave = np.asarray(hdu.data[col], dtype=np.float64)
                    finite = wave[np.isfinite(wave)]
                    if finite.size >= 2 and float(np.max(finite)) > float(np.min(finite)):
                        order_ranges.append((float(np.min(finite)), float(np.max(finite))))
                    break

    if not order_ranges:
        if fallback_order_wavs is not None:
            return list(fallback_order_wavs)
        raise ValueError(
            f"No valid orders detected in '{filename}'. Ensure table HDUs contain 'wave' or 'wl' columns."
        )
    return order_ranges
