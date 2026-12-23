"""
Doppler shift calculations and optional stellar RV jitter for radial velocity simulations.
"""

import numpy as np
from ..utils.constants import SPEED_OF_LIGHT


def apply_rv_shift(wavelengths, rv_m_s, berv_m_s=0.0):
    """Apply the exact VIPER Doppler shift law to wavelengths.

    Matches ``viper_upstream`` (``viper.py:366`` + ``utils/model.py:194``)::

        lambda_obs = lambda_rest * exp(rv / c) / (1 + berv / c)

    Parameters
    ----------
    wavelengths : array_like
        Rest-frame wavelength array in Angstroms.
    rv_m_s : float
        Stellar radial velocity shift in m/s.
    berv_m_s : float, optional
        Barycentric Earth radial velocity correction in m/s (default: 0.0).

    Returns
    -------
    np.ndarray
        Doppler-shifted wavelengths in ``float64``.
    """
    wave = np.asarray(wavelengths, dtype=np.float64)
    berv_factor = 1.0 + float(berv_m_s) / SPEED_OF_LIGHT
    if berv_factor <= 0.0:
        raise ValueError(f"Invalid berv_m_s={berv_m_s}: 1 + berv/c must be positive.")
    rv_factor = np.exp(float(rv_m_s) / SPEED_OF_LIGHT)
    return wave * (rv_factor / berv_factor)


def simulate_stellar_rv(times_s, i, noise_scale=1.0, rng=None):
    """Draw a synthetic stellar activity RV jitter term in m/s."""
    generator = rng if rng is not None else np.random.default_rng()
    return float(generator.normal(0.0, 1.5 * float(noise_scale)))
