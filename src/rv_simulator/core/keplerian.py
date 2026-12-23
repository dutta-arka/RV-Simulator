"""
Keplerian orbital mechanics for planetary systems with exact eccentric solver.
"""

import numpy as np
from math import pi, sin, cos, sqrt, radians, atan2
from ..utils.constants import G, M_SUN, M_EARTH, SPEED_OF_LIGHT


def solve_kepler(mean_anomaly, ecc, tol=1e-12, max_iter=100):
    """Solve Kepler's equation ``M = E - e * sin(E)`` for eccentric anomaly ``E``.

    Supports scalar or array-like ``mean_anomaly`` and ``0 <= ecc < 1``.
    """
    if not (0.0 <= ecc < 1.0):
        raise ValueError(f"Eccentricity must satisfy 0 <= ecc < 1, got {ecc}.")

    m_arr = np.asarray(mean_anomaly, dtype=np.float64)
    scalar = m_arr.ndim == 0
    m_wrapped = np.remainder(m_arr, 2.0 * np.pi)

    if ecc == 0.0:
        return float(m_wrapped) if scalar else m_wrapped

    # Robust initial guess (Danby / standard high-e heuristic)
    if ecc < 0.8:
        ecc_anom = m_wrapped.copy()
    else:
        ecc_anom = np.full_like(m_wrapped, np.pi)

    for _ in range(max_iter):
        f_val = ecc_anom - ecc * np.sin(ecc_anom) - m_wrapped
        f_prime = 1.0 - ecc * np.cos(ecc_anom)
        delta = f_val / f_prime
        ecc_anom -= delta
        if np.all(np.abs(delta) < tol):
            break
    else:
        raise RuntimeError(f"Kepler solver failed to converge for ecc={ecc} after {max_iter} iterations.")

    return float(ecc_anom) if scalar else ecc_anom


def parse_planets(planets_str):
    """Parse planet parameters from semicolon-separated string.

    Each entry accepts ``mass_Mearth,period_days,ecc,inc_deg[,omega_deg[,t0_days]]``.
    Default ``omega_deg=-90.0`` matches the circular ``K * sin(2*pi*t/P)`` phase convention.
    """
    planets = []
    if not str(planets_str).strip():
        raise ValueError("planets_str cannot be empty.")

    for entry in str(planets_str).split(";"):
        entry = entry.strip()
        if not entry:
            continue
        fields = [float(x.strip()) for x in entry.split(",")]
        if len(fields) not in (4, 5, 6):
            raise ValueError(
                f"Invalid planet entry {entry!r}: expected 4-6 comma-separated values "
                "(mass,period,ecc,inc[,omega[,t0]])."
            )
        mass, period, ecc, inc = fields[:4]
        omega_deg = fields[4] if len(fields) >= 5 else -90.0
        t0_days = fields[5] if len(fields) == 6 else 0.0

        if mass < 0:
            raise ValueError(f"Planet mass must be non-negative, got {mass}.")
        if period <= 0:
            raise ValueError(f"Planet period must be positive, got {period}.")
        if not (0.0 <= ecc < 1.0):
            raise ValueError(f"Planet eccentricity must be in [0, 1), got {ecc}.")

        planets.append({
            "mass": mass * M_EARTH,
            "period": period * 86400.0,
            "ecc": ecc,
            "inc": radians(inc),
            "omega": radians(omega_deg),
            "t0": t0_days * 86400.0,
        })

    if not planets:
        raise ValueError("No valid planets parsed from planets_str.")
    return planets


def keplerian_velocity(star_mass, planet, times, use_gr=False):
    """Calculate exact Keplerian RV curve (m/s) for a single planet.

    Parameters
    ----------
    star_mass : float
        Stellar mass in kg.
    planet : dict
        Keys: ``mass`` (kg), ``period`` (s), ``ecc``, ``inc`` (rad),
        and optional ``omega`` (rad, default ``-pi/2``) and ``t0`` (s, default ``0.0``).
    times : array_like
        Observation times in seconds.
    use_gr : bool, optional
        Include leading-order GR correction factor on semi-amplitude ``K``.
    """
    period = float(planet["period"])
    ecc = float(planet["ecc"])
    inc = float(planet["inc"])
    p_mass = float(planet["mass"])
    omega = float(planet.get("omega", -0.5 * pi))
    t0 = float(planet.get("t0", 0.0))

    if period <= 0.0:
        raise ValueError(f"Planet period must be positive, got {period}.")
    if not (0.0 <= ecc < 1.0):
        raise ValueError(f"Planet eccentricity must be in [0, 1), got {ecc}.")

    total_mass = float(star_mass) + p_mass
    if total_mass <= 0.0:
        raise ValueError("Total system mass must be positive.")

    a = (G * total_mass * period**2 / (4.0 * pi**2)) ** (1.0 / 3.0)
    k_amp = (2.0 * pi * a * sin(inc)) / (period * sqrt(1.0 - ecc**2)) * (p_mass / total_mass)

    if use_gr:
        gr_factor = 1.0 + (3.0 * G * float(star_mass)) / (a * SPEED_OF_LIGHT**2 * (1.0 - ecc**2))
        k_amp *= gr_factor

    t_arr = np.asarray(times, dtype=np.float64)
    mean_anom = 2.0 * pi * (t_arr - t0) / period
    ecc_anom = solve_kepler(mean_anom, ecc)
    true_anom = 2.0 * np.arctan2(
        sqrt(1.0 + ecc) * np.sin(0.5 * ecc_anom),
        sqrt(1.0 - ecc) * np.cos(0.5 * ecc_anom),
    )
    rv = k_amp * (np.cos(omega + true_anom) + ecc * cos(omega))
    return rv.astype(np.float64)


def calculate_keplerian_rv(
    times,
    period,
    mass_planet=None,
    mass_star=1.0,
    ecc=0.0,
    inc=90.0,
    omega=-90.0,
    t0=0.0,
    K=None,
    use_gr=False,
):
    """Calculate exact Keplerian RV curve (m/s) in convenient astronomical units.

    Parameters
    ----------
    times : array_like
        Observation times in days.
    period : float
        Orbital period in days.
    mass_planet : float, optional
        Planet mass in Earth masses (required if ``K`` is not provided).
    mass_star : float, optional
        Star mass in solar masses (default: 1.0).
    ecc : float, optional
        Orbital eccentricity in ``[0, 1)`` (default: 0.0).
    inc : float, optional
        Orbital inclination in degrees (default: 90.0).
    omega : float, optional
        Argument of periastron in degrees (default: -90.0, so circular orbits equal ``K*sin(2*pi*t/P)``).
    t0 : float, optional
        Time of periastron passage in days (default: 0.0).
    K : float, optional
        Direct RV semi-amplitude in m/s (overrides ``mass_planet``/``mass_star``/``inc``).
    use_gr : bool, optional
        Apply leading-order GR semi-amplitude correction (when using masses).
    """
    if period <= 0.0:
        raise ValueError(f"period must be positive, got {period}.")
    if not (0.0 <= ecc < 1.0):
        raise ValueError(f"ecc must be in [0, 1), got {ecc}.")

    t_arr = np.asarray(times, dtype=np.float64)
    if K is not None:
        omega_rad = radians(float(omega))
        mean_anom = 2.0 * pi * (t_arr - float(t0)) / float(period)
        ecc_anom = solve_kepler(mean_anom, float(ecc))
        true_anom = 2.0 * np.arctan2(
            sqrt(1.0 + ecc) * np.sin(0.5 * ecc_anom),
            sqrt(1.0 - ecc) * np.cos(0.5 * ecc_anom),
        )
        return (float(K) * (np.cos(omega_rad + true_anom) + float(ecc) * cos(omega_rad))).astype(np.float64)

    if mass_planet is None:
        raise ValueError("Either mass_planet (Earth masses) or K (m/s) must be provided.")

    planet = {
        "mass": float(mass_planet) * M_EARTH,
        "period": float(period) * 86400.0,
        "ecc": float(ecc),
        "inc": radians(float(inc)),
        "omega": radians(float(omega)),
        "t0": float(t0) * 86400.0,
    }
    return keplerian_velocity(float(mass_star) * M_SUN, planet, t_arr * 86400.0, use_gr=use_gr)


def simulate_planetary_system(star_mass, planets_str, obs_times_dt, use_gr=False):
    """Simulate a combined RV curve (m/s) for a multi-planet system.

    Parameters
    ----------
    star_mass : float
        Star mass in solar masses.
    planets_str : str
        Semicolon-separated planet parameter entries.
    obs_times_dt : list of datetime
        Observation timestamps.
    use_gr : bool, optional
        Apply leading-order GR corrections.
    """
    if not obs_times_dt:
        raise ValueError("obs_times_dt must contain at least one timestamp.")

    star_mass_kg = float(star_mass) * M_SUN
    planets = parse_planets(planets_str)

    t0 = obs_times_dt[0]
    times_sec = np.array([(t - t0).total_seconds() for t in obs_times_dt], dtype=np.float64)

    total_vel = np.zeros_like(times_sec, dtype=np.float64)
    for planet in planets:
        total_vel += keplerian_velocity(star_mass_kg, planet, times_sec, use_gr=use_gr)

    return total_vel
