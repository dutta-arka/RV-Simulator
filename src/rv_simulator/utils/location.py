"""
Observatory location helpers and FITS header metadata extraction.
"""

import warnings
import numpy as np
from astropy.io import fits
from astropy.coordinates import EarthLocation, SkyCoord
import astropy.units as u
from .constants import (
    DEFAULT_TEL_LAT,
    DEFAULT_TEL_LON,
    DEFAULT_TEL_ELEV,
    DEFAULT_RA_HOURS,
    DEFAULT_DEC_DEG,
    DEFAULT_EXPTIME,
)


def get_observer_location(site=None, loc=None):
    """Return an ``astropy.coordinates.EarthLocation`` for the observatory.

    Precedence:
      1. ``loc``: manual ``"lat,lon,height"`` string (deg, deg, m) or 3-tuple/list.
      2. ``site``: observatory name recognized by astropy (``EarthLocation.of_site``).
      3. Default telescope coordinates matching ``inst_DEFAULT.py``.
    """
    if loc is not None:
        if isinstance(loc, (list, tuple, np.ndarray)):
            parts = list(loc)
        else:
            raw = str(loc).strip()
            parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError(
                f"Invalid loc specification {loc!r}. Expected 'lat,lon,height' (deg,deg,m)."
            )
        try:
            lat, lon, height = (float(p) for p in parts)
        except ValueError as exc:
            raise ValueError(f"Non-numeric coordinate in loc={loc!r}.") from exc
        if not (-90.0 <= lat <= 90.0):
            raise ValueError(f"Latitude out of range [-90, 90]: {lat}")
        if not (-360.0 <= lon <= 360.0):
            raise ValueError(f"Longitude out of range [-360, 360]: {lon}")
        return EarthLocation.from_geodetic(lat=lat * u.deg, lon=lon * u.deg, height=height * u.m)

    if site is not None and str(site).strip():
        return EarthLocation.of_site(str(site).strip())

    return EarthLocation.from_geodetic(
        lat=DEFAULT_TEL_LAT * u.deg,
        lon=DEFAULT_TEL_LON * u.deg,
        height=DEFAULT_TEL_ELEV * u.m,
    )


def _get_header_float(hdr, keys):
    """Return the first valid finite float header value matching any key in ``keys``."""
    for key in keys:
        if key in hdr and hdr[key] is not None:
            try:
                val = float(hdr[key])
                if np.isfinite(val):
                    return val
            except (TypeError, ValueError):
                continue
    return None


def extract_location_from_fits(filename):
    """Extract ``EarthLocation`` from common observatory FITS header keywords.

    Returns ``None`` if insufficient valid location metadata is present.
    """
    with fits.open(filename, ignore_blank=True) as hdul:
        hdr = hdul[0].header

    # Standard FITS-WCS convention: OBSGEO-L is longitude, OBSGEO-B is latitude.
    lat = _get_header_float(hdr, ["TEL GEOLAT", "HIERARCH TEL GEOLAT", "OBSGEO-B", "SITELAT", "LAT-OBS", "LATITUDE"])
    lon = _get_header_float(hdr, ["TEL GEOLON", "HIERARCH TEL GEOLON", "OBSGEO-L", "SITELON", "LON-OBS", "LONGITUD"])
    elev = _get_header_float(hdr, ["TEL GEOELEV", "HIERARCH TEL GEOELEV", "OBSGEO-H", "SITEELEV", "ALT-OBS", "ELEVATIO"])

    if lat is None or lon is None:
        return None
    if elev is None:
        elev = 0.0

    try:
        return EarthLocation.from_geodetic(lat=lat * u.deg, lon=lon * u.deg, height=elev * u.m)
    except Exception as exc:
        warnings.warn(f"Failed to construct EarthLocation from '{filename}': {exc}")
        return None


def extract_target_and_exptime_from_fits(filename):
    """Extract ``(ra_hours, dec_deg, exptime_s)`` from a FITS primary header.

    Falls back to ``inst_DEFAULT.py`` defaults when keys are missing or non-numeric.
    """
    with fits.open(filename, ignore_blank=True) as hdul:
        hdr = hdul[0].header

    ra_val = _get_header_float(hdr, ["RA", "OBJRA", "TARGRA"])
    dec_val = _get_header_float(hdr, ["DEC", "OBJDEC", "TARGDEC"])
    exptime = _get_header_float(hdr, ["EXP", "EXPTIME", "ITIME", "HIERARCH ESO DET DIT"])

    if ra_val is None or dec_val is None:
        ra_raw = hdr.get("RA")
        dec_raw = hdr.get("DEC")
        if isinstance(ra_raw, str) and isinstance(dec_raw, str):
            try:
                coord = SkyCoord(ra_raw, dec_raw, unit=(u.hourangle, u.deg))
                ra_val = float(coord.ra.hour)
                dec_val = float(coord.dec.deg)
            except Exception:
                pass

    ra_hours = DEFAULT_RA_HOURS if ra_val is None else float(ra_val)
    dec_deg = DEFAULT_DEC_DEG if dec_val is None else float(dec_val)
    exp_s = DEFAULT_EXPTIME if (exptime is None or exptime < 0.0) else float(exptime)
    return ra_hours, dec_deg, exp_s
