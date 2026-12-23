"""
Helper parsing and validation utilities for RV simulations.
"""

import ast
import re
from datetime import datetime, timedelta, timezone
import numpy as np


def parse_ip_width(ip_width_str, num_obs, rng=None):
    """Parse IP width specification into an array of length ``num_obs``.

    Accepted forms:
      - Scalar float/int or string (e.g. ``"2.0"``): constant width for all observations.
      - Two-element range string/list (e.g. ``"[1.8, 2.2]"``): uniform random draw per obs.
      - Explicit list of length ``num_obs`` (e.g. ``"[1.8, 2.0, 2.1]"``).
    """
    if num_obs < 1:
        raise ValueError(f"num_obs must be >= 1, got {num_obs}.")

    if isinstance(ip_width_str, (int, float)):
        val = float(ip_width_str)
        if not np.isfinite(val) or val <= 0:
            raise ValueError(f"ip_width must be positive and finite, got {val}.")
        return np.full(num_obs, val, dtype=np.float64)

    if isinstance(ip_width_str, (list, tuple, np.ndarray)):
        parsed = list(ip_width_str)
    else:
        raw = str(ip_width_str).strip()
        if not raw:
            raise ValueError("ip_width string cannot be empty.")
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"Invalid ip_width specification: {ip_width_str!r}") from exc

    if isinstance(parsed, (int, float)):
        val = float(parsed)
        if not np.isfinite(val) or val <= 0:
            raise ValueError(f"ip_width must be positive and finite, got {val}.")
        return np.full(num_obs, val, dtype=np.float64)

    if not isinstance(parsed, (list, tuple)):
        raise ValueError(f"Invalid ip_width type: {type(parsed).__name__}")

    vals = [float(x) for x in parsed]
    if any((not np.isfinite(v) or v <= 0) for v in vals):
        raise ValueError(f"All ip_width values must be positive and finite, got {vals}.")

    if len(vals) == 1:
        return np.full(num_obs, vals[0], dtype=np.float64)
    if len(vals) == 2 and num_obs != 2:
        low, high = min(vals[0], vals[1]), max(vals[0], vals[1])
        generator = rng if rng is not None else np.random.default_rng()
        return generator.uniform(low, high, size=num_obs).astype(np.float64)
    if len(vals) == num_obs:
        return np.asarray(vals, dtype=np.float64)

    raise ValueError(
        f"ip_width list length ({len(vals)}) must be 1, 2 (range), or match num_obs ({num_obs})."
    )


def parse_time_step(time_step_str):
    """Parse time step string such as ``'3d0h'``, ``'5d12h30m'``, ``'2.5'`` (days) into ``timedelta``."""
    raw = str(time_step_str).strip().lower()
    if not raw:
        raise ValueError("time_step cannot be empty.")

    try:
        days = float(raw)
        if days <= 0:
            raise ValueError(f"time_step must be positive, got {time_step_str!r}.")
        return timedelta(days=days)
    except ValueError as exc:
        if "positive" in str(exc):
            raise

    pattern = re.compile(r'^(?:(\d+(?:\.\d+)?)d)?(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?$')
    match = pattern.match(raw)
    if not match or not any(match.groups()):
        raise ValueError(
            f"Invalid time_step format: {time_step_str!r}. "
            "Expected e.g. '3d0h', '5d', '12h30m', or numeric days."
        )

    days = float(match.group(1) or 0.0)
    hours = float(match.group(2) or 0.0)
    minutes = float(match.group(3) or 0.0)
    seconds = float(match.group(4) or 0.0)
    delta = timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)
    if delta.total_seconds() <= 0:
        raise ValueError(f"time_step must be positive, got {time_step_str!r}.")
    return delta


def parse_iso_utc_naive(date_input):
    """Parse an ISO datetime string or ``datetime`` into a naive UTC ``datetime``."""
    if isinstance(date_input, datetime):
        dt = date_input
    else:
        s = str(date_input).strip()
        if s.endswith(("Z", "z")):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
        except ValueError as exc:
            raise ValueError(f"Invalid ISO datetime string: {date_input!r}") from exc
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def parse_date_list(date_list_input):
    """Parse observation dates from a list literal string, comma-separated string, or list."""
    if isinstance(date_list_input, (list, tuple)):
        items = list(date_list_input)
    else:
        raw = str(date_list_input).strip()
        if not raw:
            raise ValueError("date_list cannot be empty.")
        if raw.startswith("["):
            try:
                parsed = ast.literal_eval(raw)
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f"Invalid date_list literal: {date_list_input!r}") from exc
            if not isinstance(parsed, (list, tuple)):
                raise ValueError("date_list must evaluate to a list of ISO date strings.")
            items = list(parsed)
        else:
            items = [s.strip() for s in raw.split(",") if s.strip()]

    if not items:
        raise ValueError("date_list must contain at least one observation date.")

    obs_times = []
    for item in items:
        try:
            obs_times.append(parse_iso_utc_naive(item))
        except ValueError as exc:
            raise ValueError(f"Invalid ISO datetime string in date_list: {item!r}") from exc
    return obs_times


def filter_overlapping_orders(order_ranges, fts_wave, star_wave=None, min_overlap=1.0, keep_empty=False):
    """Trim/filter ``(min, max)`` order ranges to overlap with ``fts_wave`` (and optional ``star_wave``).

    When ``keep_empty=True``, non-overlapping orders are kept as ``(0.0, 0.0)`` tuples
    so downstream VIPER order indices remain aligned with the original order list.
    """
    fts_wave = np.asarray(fts_wave, dtype=np.float64)
    if fts_wave.size == 0:
        raise ValueError("fts_wave is empty.")

    w_lo = float(np.nanmin(fts_wave))
    w_hi = float(np.nanmax(fts_wave))
    if star_wave is not None:
        star_wave = np.asarray(star_wave, dtype=np.float64)
        if star_wave.size == 0:
            raise ValueError("star_wave is empty.")
        w_lo = max(w_lo, float(np.nanmin(star_wave)))
        w_hi = min(w_hi, float(np.nanmax(star_wave)))

    filtered = []
    for start, end in order_ranges:
        a = max(float(start), w_lo)
        b = min(float(end), w_hi)
        if b > a + min_overlap:
            filtered.append((a, b))
        elif keep_empty:
            filtered.append((0.0, 0.0))

    if not any(b > a for a, b in filtered):
        raise ValueError(
            f"No spectral orders overlap with FTS range [{w_lo:.2f}, {w_hi:.2f}] A."
        )
    return filtered
