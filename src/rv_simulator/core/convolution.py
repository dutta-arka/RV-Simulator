"""
Instrumental profile (IP) convolution and fixed detector grid construction.
"""

import numpy as np
from scipy.special import wofz
from ..utils.constants import SPEED_OF_LIGHT, VIPER_IP_HALF_SIZE, POINTS_PER_ORDER
from .doppler import simulate_stellar_rv  # re-exported for backward compatibility


def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Create a normalized symmetric Gaussian kernel of length ``size``."""
    if sigma <= 0:
        kernel = np.zeros(size, dtype=np.float64)
        kernel[size // 2] = 1.0
        return kernel
    x = np.arange(size, dtype=np.float64) - size // 2
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    return kernel / np.sum(kernel)


def _bigaussian_kernel(half_size: int, sigma: float, asymmetry: float) -> np.ndarray:
    """Create a normalized asymmetric (bi-Gaussian) kernel of length ``2*half_size + 1``."""
    if not (-1.0 < asymmetry < 1.0):
        raise ValueError(f"asymmetry must be strictly between -1 and 1, got {asymmetry}.")
    if sigma <= 0:
        kernel = np.zeros(2 * half_size + 1, dtype=np.float64)
        kernel[half_size] = 1.0
        return kernel
    x = np.arange(-half_size, half_size + 1, dtype=np.float64)
    sigma_left = sigma * (1.0 + asymmetry)
    sigma_right = sigma * (1.0 - asymmetry)
    kernel = np.where(
        x < 0.0,
        np.exp(-0.5 * (x / sigma_left) ** 2),
        np.exp(-0.5 * (x / sigma_right) ** 2),
    )
    return kernel / np.sum(kernel)


def _voigt_kernel(half_size: int, sigma: float, gamma: float) -> np.ndarray:
    """Create a normalized Voigt profile kernel of length ``2*half_size + 1``."""
    if sigma <= 0 and gamma <= 0:
        kernel = np.zeros(2 * half_size + 1, dtype=np.float64)
        kernel[half_size] = 1.0
        return kernel
    sigma_eff = max(float(sigma), 1e-6)
    gamma_eff = max(float(gamma), 0.0)
    x = np.linspace(-half_size, half_size, 2 * half_size + 1, dtype=np.float64)
    z = (x + 1j * gamma_eff) / (sigma_eff * np.sqrt(2.0))
    kernel = np.real(wofz(z)) / (sigma_eff * np.sqrt(2.0 * np.pi))
    return kernel / np.sum(kernel)


def build_ip_kernel(dv_kms, width_kms, ip_type="gaussian", asymmetry=0.0, gamma_kms=0.0, half_bins=VIPER_IP_HALF_SIZE):
    """Build a normalized IP kernel on a velocity grid with spacing ``dv_kms``."""
    if dv_kms <= 0:
        raise ValueError(f"dv_kms must be positive, got {dv_kms}.")
    sigma_bins = float(width_kms) / float(dv_kms)
    gamma_bins = float(gamma_kms) / float(dv_kms)

    if ip_type == "gaussian":
        return _gaussian_kernel(2 * half_bins + 1, sigma_bins)
    if ip_type == "bigaussian":
        return _bigaussian_kernel(half_bins, sigma_bins, float(asymmetry))
    if ip_type == "voigt":
        return _voigt_kernel(half_bins, sigma_bins, gamma_bins)
    raise ValueError(f"Invalid ip_type: {ip_type!r}. Expected 'gaussian', 'bigaussian', or 'voigt'.")


def create_curved_order_grid(w_start, w_end, n_pixels=POINTS_PER_ORDER, deg_wave=3):
    """Create a strictly monotonic curved TLS echelle grating wavelength grid.

    Adding small quadratic/cubic curvature prevents a singular ``wave2``/``wave3``
    Jacobian when VIPER fits ``deg_wave >= 2``.
    """
    a = float(w_start)
    b = float(w_end)
    if b <= a:
        raise ValueError(f"Invalid order range ({a}, {b}): end must exceed start.")
    if n_pixels < 2:
        raise ValueError(f"n_pixels must be >= 2, got {n_pixels}.")

    px = np.arange(n_pixels, dtype=np.float64)
    if deg_wave >= 2:
        xc = 0.5 * (n_pixels - 1)
        w_mid = 0.5 * (a + b)
        w1 = (b - a) / (n_pixels - 1)
        # Scale TLS curvature coefficients relative to the nominal ~80 A TLS order width
        # so narrow manual orders remain strictly monotonic.
        span_scale = (b - a) / 80.0
        c2 = 2.0e-6 * span_scale
        c3 = 1.0e-10 * span_scale
        w_raw = w_mid + w1 * (px - xc) + c2 * (px - xc) ** 2 + c3 * (px - xc) ** 3
        w_grid = a + (b - a) * (w_raw - w_raw[0]) / (w_raw[-1] - w_raw[0])
        if np.any(np.diff(w_grid) <= 0):
            raise RuntimeError(f"Non-monotonic curved wavelength grid generated for ({a}, {b}).")
        return w_grid.astype(np.float64)

    return np.linspace(a, b, n_pixels, dtype=np.float64)


def create_instrument_grids(
    order_ranges,
    oversample_factor=1,
    default_pixels=POINTS_PER_ORDER,
    curved=True,
    deg_wave=3,
    keep_empty=False,
):
    """Create fixed detector wavelength grids for each spectral order.

    Returns a list of ``(wave_grid, d_log_wave)`` tuples with ``float64`` precision.
    When ``curved=True`` (default), each valid order has strictly ``default_pixels``
    (2048) points with realistic monotonic curved TLS dispersion.
    """
    instrument_grids = []
    for start, end in order_ranges:
        if end <= start:
            if keep_empty:
                instrument_grids.append((np.array([0.0], dtype=np.float64), 0.0))
            continue

        if curved:
            n_pts = int(default_pixels) * max(int(oversample_factor), 1)
            wave_grid = create_curved_order_grid(start, end, n_pixels=n_pts, deg_wave=deg_wave)
            d_log_wave = float(np.median(np.diff(np.log(wave_grid))))
        else:
            log_start = np.log(float(start))
            log_end = np.log(float(end))
            n_pts = max(int(default_pixels) * max(int(oversample_factor), 1), 2)
            log_wave_grid = np.linspace(log_start, log_end, n_pts, dtype=np.float64)
            wave_grid = np.exp(log_wave_grid)
            d_log_wave = float(log_wave_grid[1] - log_wave_grid[0])

        instrument_grids.append((wave_grid, d_log_wave))

    return instrument_grids


def convolve_IP_on_uniform_grid(
    flux_uni,
    d_log_wave,
    width_kms,
    ip_type="gaussian",
    asymmetry=0.0,
    gamma=0.0,
    half_bins=VIPER_IP_HALF_SIZE,
):
    """Convolve flux sampled on a uniform log-lambda grid with an instrumental profile.

    Uses fixed ``half_bins=VIPER_IP_HALF_SIZE`` (70) and ``mode='valid'`` to match VIPER.
    """
    flux_arr = np.asarray(flux_uni, dtype=np.float64)
    if flux_arr.size < 2 * half_bins + 1:
        raise ValueError(
            f"flux_uni length ({flux_arr.size}) must be >= 2*half_bins + 1 ({2 * half_bins + 1})."
        )
    if d_log_wave <= 0:
        raise ValueError(f"d_log_wave must be positive, got {d_log_wave}.")

    dv_per_bin = float(d_log_wave) * (SPEED_OF_LIGHT / 1000.0)
    kernel = build_ip_kernel(
        dv_kms=dv_per_bin,
        width_kms=width_kms,
        ip_type=ip_type,
        asymmetry=asymmetry,
        gamma_kms=gamma,
        half_bins=half_bins,
    )
    return np.convolve(flux_arr, kernel, mode="valid").astype(np.float64)
