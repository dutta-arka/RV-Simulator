#!/usr/bin/env python3
"""
Stress Test Part 1: Planet Injection & Recovery inside CLEAN_TLS_SIMULATOR.

Injected planet:
  - m_p   = 8.79 M_earth
  - M_*   = 0.88 M_sun
  - P     = 74.0 days
  - e     = 0.1
  - i     = 90.0 deg
  - omega = -90.0 deg (keplerian.py default)
  - t0    = 0.0 days (keplerian.py default)
  - N_obs = 100 over 170.0 days
  - Noise = mild photon noise (-snr 3000)

Subcommands:
  python3 stress_test_planet1.py generate
  python3 stress_test_planet1.py analyze
"""

import argparse
import os
import subprocess
import sys
from datetime import datetime, timedelta

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.timeseries import LombScargle
from scipy.optimize import brentq, curve_fit
from scipy.stats import pearsonr

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rv_simulator.core.keplerian import (
    calculate_keplerian_rv,
    parse_planets,
    simulate_planetary_system,
)
from rv_simulator.utils.constants import G, M_EARTH, M_SUN

# --- Planet & observing parameters ---
MASS_PLANET_ME = 8.79
MASS_STAR_MS = 0.88
PERIOD_DAYS = 74.0
ECC = 0.1
INC_DEG = 90.0
OMEGA_DEG = -90.0
T0_DAYS = 0.0
NUM_OBS = 100
SPAN_DAYS = 170.0
START_DATE = datetime(2025, 2, 15, 0, 0, 0)
SNR = 3000.0
SEED = 20261224
PLANETS_STR = f"{MASS_PLANET_ME},{PERIOD_DAYS},{ECC},{INC_DEG},{OMEGA_DEG},{T0_DAYS}"

INJECTED_NPZ = os.path.join(HERE, "planet1_injected.npz")
VIPER_FITS = os.path.join(HERE, "planet1_rvo_par.fits")
PLOT_PATH = os.path.join(HERE, "planet1_recovery.png")


def k_from_mass(mass_earth, mass_star_msun, period_days, ecc, inc_deg=90.0):
    """Exact RV semi-amplitude K (m/s) from planet mass (M_earth)."""
    mp = float(mass_earth) * M_EARTH
    ms = float(mass_star_msun) * M_SUN
    mtot = ms + mp
    p_s = float(period_days) * 86400.0
    inc = np.radians(float(inc_deg))
    a = (G * mtot * p_s**2 / (4.0 * np.pi**2)) ** (1.0 / 3.0)
    return (2.0 * np.pi * a * np.sin(inc)) / (p_s * np.sqrt(1.0 - ecc**2)) * (mp / mtot)


def msini_from_k(k_ms, mass_star_msun, period_days, ecc):
    """Invert exact K equation for minimum mass m*sin(i) in Earth masses (i=90 deg)."""
    def resid(mp_earth):
        return k_from_mass(mp_earth, mass_star_msun, period_days, ecc, inc_deg=90.0) - k_ms
    return float(brentq(resid, 1e-6, 1e5))


def cmd_generate():
    rng = np.random.default_rng(SEED)
    # 100 observations spanning exactly 170.0 days with mild realistic jitter
    day_offsets = np.linspace(0.0, SPAN_DAYS, NUM_OBS, dtype=np.float64)
    jitter = rng.uniform(-0.6, 0.6, NUM_OBS)
    jitter[0] = 0.0
    jitter[-1] = 0.0
    day_offsets = np.clip(day_offsets + jitter, 0.0, SPAN_DAYS)
    day_offsets.sort()

    obs_times = [START_DATE + timedelta(days=float(d)) for d in day_offsets]
    date_list = [t.isoformat(timespec="milliseconds") for t in obs_times]

    # Generate velocity list using the existing simulator keplerian module
    vel_list = simulate_planetary_system(MASS_STAR_MS, PLANETS_STR, obs_times)
    k_true = k_from_mass(MASS_PLANET_ME, MASS_STAR_MS, PERIOD_DAYS, ECC, INC_DEG)

    # Sanity cross-check against calculate_keplerian_rv
    vel_check = calculate_keplerian_rv(
        day_offsets,
        period=PERIOD_DAYS,
        mass_planet=MASS_PLANET_ME,
        mass_star=MASS_STAR_MS,
        ecc=ECC,
        inc=INC_DEG,
        omega=OMEGA_DEG,
        t0=T0_DAYS,
    )
    max_diff = float(np.max(np.abs(vel_list - vel_check)))

    np.savez(
        INJECTED_NPZ,
        days=day_offsets,
        dates=np.array(date_list),
        vel_list=vel_list,
        mass_planet_me=MASS_PLANET_ME,
        mass_star_ms=MASS_STAR_MS,
        period_days=PERIOD_DAYS,
        ecc=ECC,
        inc_deg=INC_DEG,
        omega_deg=OMEGA_DEG,
        t0_days=T0_DAYS,
        k_true_ms=k_true,
        snr=SNR,
    )

    print("=" * 64)
    print("STRESS TEST PART 1 - INJECTED KEPLERIAN SIGNAL")
    print("=" * 64)
    print(f"planets_str      : {PLANETS_STR}")
    print(f"m_p              : {MASS_PLANET_ME:.4f} M_earth")
    print(f"M_*              : {MASS_STAR_MS:.4f} M_sun")
    print(f"Period P         : {PERIOD_DAYS:.4f} days ({SPAN_DAYS/PERIOD_DAYS:.2f} cycles)")
    print(f"Eccentricity e   : {ECC:.4f}")
    print(f"Inclination i    : {INC_DEG:.2f} deg")
    print(f"omega            : {OMEGA_DEG:.2f} deg | t0 = {T0_DAYS:.2f} d")
    print(f"Exact K_true     : {k_true:.6f} m/s")
    print(f"RV range         : [{vel_list.min():.4f}, {vel_list.max():.4f}] m/s")
    print(f"Max cross-check  : {max_diff:.3e} m/s")
    print(f"N_obs / span     : {NUM_OBS} obs over {day_offsets[-1] - day_offsets[0]:.3f} days")
    print(f"Mild photon SNR  : {SNR:.0f} (per pixel)")
    print(f"Saved truth      : {INJECTED_NPZ}")
    print("=" * 64)

    # Call generator_simulation.py directly via CLI with the generated -vel_list and -date_list
    vel_str = "[" + ", ".join(f"{v:.8f}" for v in vel_list) + "]"
    date_str = "[" + ", ".join(f"'{d}'" for d in date_list) + "]"

    cmd = [
        sys.executable,
        os.path.join(HERE, "generator_simulation.py"),
        "-mode", "default",
        "-file", os.path.join("examples", "sample_spectra", "spectrum.csv"),
        "-num_obs", str(NUM_OBS),
        "-vel_list", vel_str,
        "-date_list", date_str,
        "-ip_width", "[1.80, 2.20]",
        "-ip_type", "gaussian",
        "-oversampling", "1",
        "-deg_wave", "3",
        "-broaden_kms", "5.0",
        "-snr", str(SNR),
        "-seed", str(SEED),
        "-template",
        "-save_truth",
        "-output_dir", "sim_data",
    ]
    print("\nRunning generator_simulation.py ...")
    subprocess.run(cmd, cwd=HERE, check=True)


def cmd_analyze():
    inj = np.load(INJECTED_NPZ, allow_pickle=True)
    days = inj["days"].astype(np.float64)
    rv_true_orig = inj["vel_list"].astype(np.float64)
    k_true = float(inj["k_true_ms"])
    p_true = float(inj["period_days"])
    e_true = float(inj["ecc"])
    omega_true = float(inj["omega_deg"])
    t0_true = float(inj["t0_days"])
    ms_true = float(inj["mass_star_ms"])
    mp_true = float(inj["mass_planet_me"])

    with fits.open(VIPER_FITS) as hdul:
        obs = hdul[1].data
        ord_tab = hdul[2].data
        bjd_raw = np.asarray(obs["BJD"], dtype=np.float64)
        rv_comb_raw = np.asarray(obs["RV"], dtype=np.float64)
        erv_comb_raw = np.asarray(obs["e_RV"], dtype=np.float64)
        berv_raw = np.asarray(obs["BERV"], dtype=np.float64)
        orders = np.unique(ord_tab["order"])
        n_obs = len(bjd_raw)

    # Sort VIPER output chronologically by BJD (fixes lexicographic 1, 10, 100, 2... filename order)
    order_idx = np.argsort(bjd_raw)
    bjd = bjd_raw[order_idx]
    berv = berv_raw[order_idx]
    rv_viper_comb = rv_comb_raw[order_idx]
    erv_viper_comb = erv_comb_raw[order_idx]
    t_rel = bjd - bjd[0]

    # Map each chronological VIPER row back to the nearest injected day offset (sanity check)
    match_idx = np.array([int(np.argmin(np.abs(days - t))) for t in t_rel])
    max_t_match_err = float(np.max(np.abs(days[match_idx] - t_rel)))
    rv_true = rv_true_orig[match_idx]

    # Build per-order matrix (n_obs x n_orders) sorted chronologically
    rvo_mat = np.full((n_obs, len(orders)), np.nan, dtype=np.float64)
    ervo_mat = np.full((n_obs, len(orders)), np.nan, dtype=np.float64)
    for j, o in enumerate(orders):
        m = ord_tab["order"] == o
        rvo_o = np.asarray(ord_tab["rv"][m], dtype=np.float64)
        ervo_o = np.asarray(ord_tab["e_rv"][m], dtype=np.float64)
        rvo_mat[:, j] = rvo_o[order_idx]
        ervo_mat[:, j] = ervo_o[order_idx]

    # Count how many epochs VIPER dropped (NaN/inf e_RV)
    valid_viper = np.isfinite(rv_viper_comb) & np.isfinite(erv_viper_comb) & (erv_viper_comb > 0)
    n_dropped = int(np.sum(~valid_viper))

    # Also build complete unweighted mean across all finite per-order RVs (no dropped zero-crossing epochs!)
    rv_all = np.nanmean(rvo_mat, axis=1)
    # Use median valid per-order error / sqrt(n_valid_orders) as uniform error proxy when e_rv == inf
    finite_ervo = ervo_mat[np.isfinite(ervo_mat) & (ervo_mat > 0)]
    med_ord_err = float(np.median(finite_ervo))
    n_ord_finite = np.sum(np.isfinite(rvo_mat), axis=1)
    erv_all = med_ord_err / np.sqrt(np.maximum(n_ord_finite, 1))

    order_stats = []
    for j, o in enumerate(orders):
        rvo = rvo_mat[:, j]
        ervo = ervo_mat[:, j]
        m_fin = np.isfinite(rvo)
        diff = rvo[m_fin] - rv_true[m_fin]
        n_inf = int(np.sum(~np.isfinite(ervo)))
        me = float(np.median(ervo[np.isfinite(ervo)])) if np.any(np.isfinite(ervo)) else np.nan
        order_stats.append((int(o), float(np.mean(diff)), float(np.std(diff)), me, n_inf))

    rv_comb = rv_all
    erv_comb = erv_all
    rv_diff = rv_comb - rv_true
    rms_comb = float(np.std(rv_diff))
    mean_bias = float(np.mean(rv_diff))
    med_err = float(np.median(erv_comb))

    print("\n" + "=" * 68)
    print("VIPER RV EXTRACTION ACCURACY (vs. INJECTED KEPLERIAN RV)")
    print("=" * 68)
    print(f"Max time match err  : {max_t_match_err*86400:.4f} s (chronological BJD sort)")
    print(f"VIPER valid / drop  : {int(np.sum(valid_viper))}/{n_obs} (dropped {n_dropped} epochs with e_rv=inf near 0 m/s)")
    print(f"All-order mean bias : {mean_bias:+.4f} m/s")
    print(f"All-order mean RMS  : {rms_comb:.4f} m/s (est. sigma = {med_err:.4f} m/s)")
    if np.sum(valid_viper) > 0:
        d_sub = rv_viper_comb[valid_viper] - rv_true[valid_viper]
        print(f"VIPER-only subset   : bias = {np.mean(d_sub):+.4f} m/s, RMS = {np.std(d_sub):.4f} m/s")
    for o, b, s, me, n_inf in order_stats:
        print(f"  Order {o:2d}          : bias = {b:+.4f} m/s, RMS = {s:.4f} m/s, med e_rv = {me:.4f} m/s (inf={n_inf})")

    # 1. Lomb-Scargle periodogram
    ls = LombScargle(t_rel, rv_comb, erv_comb)
    freq, power = ls.autopower(minimum_frequency=1.0 / 250.0, maximum_frequency=1.0 / 5.0, samples_per_peak=20)
    periods_ls = 1.0 / freq
    idx_peak = int(np.argmax(power))
    p_ls = float(periods_ls[idx_peak])
    fap_ls = float(ls.false_alarm_probability(power[idx_peak]))

    # 2. Keplerian nonlinear least-squares fit
    def model(t, P, K, ecc, omega_deg, t0, gamma):
        return gamma + calculate_keplerian_rv(t, period=P, K=K, ecc=ecc, omega=omega_deg, t0=t0)

    k_init = 0.5 * (np.max(rv_comb) - np.min(rv_comb))
    p0 = [p_ls, k_init, 0.08, omega_true, t0_true, 0.0]
    bounds = ([20.0, 0.01, 0.0, -360.0, -p_ls, -50.0], [200.0, 20.0, 0.85, 360.0, p_ls, 50.0])

    popt, pcov = curve_fit(
        model, t_rel, rv_comb, p0=p0, sigma=erv_comb, absolute_sigma=True, bounds=bounds, maxfev=20000
    )
    perr = np.sqrt(np.diag(pcov))
    p_fit, k_fit, e_fit, w_fit, t0_fit, g_fit = popt
    p_err, k_err, e_err, w_err, t0_err, g_err = perr

    # Wrap omega difference into [-180, 180]
    def wrap180(angle):
        return (angle + 180.0) % 360.0 - 180.0

    # Derive minimum mass m*sin(i) and Monte Carlo 1-sigma uncertainty
    msini_fit = msini_from_k(k_fit, ms_true, p_fit, e_fit)
    rng_mc = np.random.default_rng(42)
    draws = rng_mc.multivariate_normal(popt, pcov, size=2000)
    msini_draws = []
    for dp, dk, de, _, _, _ in draws:
        if dp > 0 and dk > 0 and 0.0 <= de < 0.95:
            msini_draws.append(msini_from_k(dk, ms_true, dp, de))
    msini_err = float(np.std(msini_draws))

    rv_model = model(t_rel, *popt)
    resid = rv_comb - rv_model
    chi2 = float(np.sum((resid / erv_comb) ** 2))
    dof = len(rv_comb) - len(popt)
    chi2_red = chi2 / dof
    rms_resid = float(np.std(resid))

    r_berv, p_berv = pearsonr(berv, resid)
    r_berv_true, p_berv_true = pearsonr(berv, rv_diff)

    print("\n" + "=" * 64)
    print("LOMB-SCARGLE PERIODOGRAM & KEPLERIAN RECOVERY")
    print("=" * 64)
    print(f"LS Peak Period    : {p_ls:.4f} d (power = {power[idx_peak]:.4f}, FAP = {fap_ls:.3e})")
    print(f"Reduced chi^2     : {chi2_red:.4f} (chi^2 = {chi2:.1f}, dof = {dof})")
    print(f"Fit residual RMS  : {rms_resid:.4f} m/s")
    print("-" * 64)
    print(f"{'Parameter':<18} {'Injected':>12} {'Recovered':>14} {'1-sigma':>10} {'Delta/sig':>10}")
    print("-" * 64)
    print(f"{'Period P [d]':<18} {p_true:12.4f} {p_fit:14.4f} {p_err:10.4f} {(p_fit-p_true)/p_err:+10.2f}")
    print(f"{'Semi-amp K [m/s]':<18} {k_true:12.4f} {k_fit:14.4f} {k_err:10.4f} {(k_fit-k_true)/k_err:+10.2f}")
    print(f"{'Eccentricity e':<18} {e_true:12.4f} {e_fit:14.4f} {e_err:10.4f} {(e_fit-e_true)/e_err:+10.2f}")
    print(f"{'omega [deg]':<18} {omega_true:12.2f} {wrap180(w_fit):14.2f} {w_err:10.2f} {wrap180(w_fit-omega_true)/w_err:+10.2f}")
    print(f"{'t0 [d]':<18} {t0_true:12.3f} {t0_fit:14.3f} {t0_err:10.3f} {(t0_fit-t0_true)/t0_err:+10.2f}")
    print(f"{'gamma [m/s]':<18} {0.0:12.4f} {g_fit:14.4f} {g_err:10.4f} {g_fit/g_err:+10.2f}")
    print(f"{'m sin i [M_earth]':<18} {mp_true:12.4f} {msini_fit:14.4f} {msini_err:10.4f} {(msini_fit-mp_true)/msini_err:+10.2f}")
    print("-" * 64)
    print(f"Resid vs BERV     : r = {r_berv:+.4f}, p = {p_berv:.4f}")
    print(f"VIPER-True vs BERV: r = {r_berv_true:+.4f}, p = {p_berv_true:.4f}")
    print("=" * 64)

    # 3. Diagnostic 4-panel figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))
    fig.suptitle(
        f"Stress Test Part 1: Planet Injection & Recovery (SNR={SNR:.0f}, N={len(rv_comb)}, 170 d)",
        fontsize=13, fontweight="bold",
    )

    # Panel A: RV time series
    ax = axes[0, 0]
    t_dense = np.linspace(t_rel.min(), t_rel.max(), 800)
    ax.errorbar(t_rel, rv_comb, yerr=erv_comb, fmt="o", ms=4, color="#1f4e79", ecolor="#7aa6c2",
                alpha=0.85, capsize=1.5, label="VIPER RVs (Orders 19–21)")
    ax.plot(t_dense, calculate_keplerian_rv(t_dense, p_true, K=k_true, ecc=e_true, omega=omega_true, t0=t0_true),
            "--", color="#2e7d32", lw=1.6, label=f"Injected (P={p_true:.1f} d, K={k_true:.3f} m/s)")
    ax.plot(t_dense, model(t_dense, *popt), "-", color="#d32f2f", lw=1.5,
            label=f"Fit (P={p_fit:.2f} d, K={k_fit:.3f} m/s)")
    ax.set_xlabel("Time since first obs [days]")
    ax.set_ylabel("RV [m/s]")
    ax.set_title("RV Time Series & Keplerian Fit")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="best")

    # Panel B: Phase-folded curve
    ax = axes[0, 1]
    phase = ((t_rel - t0_fit) / p_fit) % 1.0
    ph_dense = np.linspace(0.0, 1.0, 500)
    t_ph = t0_fit + ph_dense * p_fit
    ax.errorbar(phase, rv_comb - g_fit, yerr=erv_comb, fmt="o", ms=4, color="#1f4e79", ecolor="#7aa6c2",
                alpha=0.85, capsize=1.5, label="VIPER RVs")
    ax.plot(ph_dense, model(t_ph, *popt) - g_fit, "-", color="#d32f2f", lw=1.8,
            label=f"Fit (e={e_fit:.3f} ± {e_err:.3f})")
    ax.set_xlabel("Orbital Phase")
    ax.set_ylabel("RV − γ [m/s]")
    ax.set_title(f"Phase-Folded Orbit (m sin i = {msini_fit:.2f} ± {msini_err:.2f} M⊕)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="best")

    # Panel C: Lomb-Scargle Periodogram
    ax = axes[1, 0]
    ax.semilogx(periods_ls, power, color="#333333", lw=1.2)
    ax.axvline(p_true, color="#2e7d32", ls="--", lw=1.5, label=f"Injected P = {p_true:.2f} d")
    ax.axvline(p_ls, color="#d32f2f", ls=":", lw=1.5, label=f"LS Peak = {p_ls:.2f} d (FAP={fap_ls:.1e})")
    ax.set_xlabel("Period [days]")
    ax.set_ylabel("Lomb-Scargle Power")
    ax.set_title("Periodogram (GLS)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="best")

    # Panel D: Residuals vs BERV
    ax = axes[1, 1]
    ax.axhline(0.0, color="k", ls="--", lw=1.0, alpha=0.6)
    ax.errorbar(berv, resid, yerr=erv_comb, fmt="o", ms=4, color="#6a1b9a", ecolor="#ba68c8",
                alpha=0.85, capsize=1.5, label=f"r = {r_berv:+.3f}, p = {p_berv:.3f}")
    ax.set_xlabel("BERV [km/s]")
    ax.set_ylabel("Fit Residual [m/s]")
    ax.set_title(f"Residuals vs. BERV (RMS = {rms_resid:.3f} m/s)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="best")

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {PLOT_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Planet injection-recovery stress test.")
    parser.add_argument("action", choices=["generate", "analyze"])
    args = parser.parse_args()
    if args.action == "generate":
        cmd_generate()
    else:
        cmd_analyze()


if __name__ == "__main__":
    main()
