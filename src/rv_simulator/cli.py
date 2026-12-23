#!/usr/bin/env python3
"""
Command-line interface for the clean TLS VIPER RV Simulator.
"""

import argparse
import ast
import glob
import os
from datetime import datetime, timedelta

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from .core.convolution import build_ip_kernel, create_instrument_grids
from .core.doppler import simulate_stellar_rv
from .io.fits_handler import (
    infer_fts_format,
    read_FTS_fits,
    read_FTS_fits_auto,
    write_default_fits,
)
from .io.spectrum_reader import (
    auto_detect_orders_from_fits,
    read_orders_from_file,
    read_spectrum_csv,
)
from .utils.constants import (
    DEFAULT_DEC_DEG,
    DEFAULT_EXPTIME,
    DEFAULT_ORDER_RANGES,
    DEFAULT_RA_HOURS,
    OUTPUT_TEMPLATE,
    OUTPUT_TEMPLATE_FILE,
    POINTS_PER_ORDER,
    SPEED_OF_LIGHT,
    SPEED_OF_LIGHT_KMS,
    VIPER_IP_HALF_SIZE,
)
from .utils.helpers import (
    filter_overlapping_orders,
    parse_date_list,
    parse_ip_width,
    parse_iso_utc_naive,
    parse_time_step,
)
from .utils.location import (
    extract_location_from_fits,
    extract_target_and_exptime_from_fits,
    get_observer_location,
)


def _normalize_negative_option_args(argv):
    """Rewrite ``['-loc', '-24.6,-70.4,2648']`` to ``['-loc=-24.6,-70.4,2648']`` for argparse."""
    if argv is None:
        import sys
        argv = sys.argv[1:]
    out = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "-loc" and i + 1 < len(argv) and argv[i + 1].startswith("-"):
            out.append(f"-loc={argv[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def main(argv=None):
    """Main entry point for the CLI."""
    parser = create_parser()
    args = parser.parse_args(_normalize_negative_option_args(argv))
    run_simulation(args)


def create_parser():
    """Create argument parser matching ``dutta-arka/RV-Simulator`` plus TLS fixes."""
    parser = argparse.ArgumentParser(
        description="Generate simulated VIPER float64 FITS files with exact RV shifts and IP convolution.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Three Operation Modes:
---------------------
1. DEFAULT MODE (default):
   Uses synthetic CSV spectrum + hardcoded TLS 2048-px order ranges
   python3 generator_simulation.py -file examples/sample_spectra/spectrum.csv -num_obs 3 -vel_list "[100,200,300]"

2. AUTO MODE:
   Auto-infers order ranges and header metadata from an observed FITS file
   python3 generator_simulation.py -mode auto -observed_spectrum obs.fits -fts_file custom.fits -num_obs 3 -vel_list "[100,200,300]"

3. MANUAL MODE:
   Uses user-provided order ranges in text format
   python3 generator_simulation.py -mode manual -orders_file my_orders.txt -fts_file custom.fits -num_obs 3 -vel_list "[100,200,300]"

Outputs:
--------
- Simulated files: <output_dir>/simulated_viper_data_1.fits, ..., simulated_viper_data_N.fits
- Optional template: <output_dir>/template_viper_data_tpl.fits (REST-frame stellar template)
        """,
    )

    parser.add_argument(
        "-mode",
        type=str,
        choices=["default", "auto", "manual"],
        default="default",
        help="Input mode: 'default', 'auto', or 'manual'.",
    )
    parser.add_argument(
        "-file",
        type=str,
        default=os.path.join("examples", "sample_spectra", "spectrum.csv"),
        help="Input CSV file for synthetic stellar spectrum.",
    )
    parser.add_argument(
        "-observed_spectrum",
        type=str,
        default=None,
        help="Path to observed spectrum FITS file (for auto/manual modes).",
    )
    parser.add_argument(
        "-fts_file",
        type=str,
        default=None,
        help="Path to FTS iodine cell FITS file (optional; defaults to FTS_default_TLS.fits).",
    )
    parser.add_argument(
        "-orders_file",
        type=str,
        default=None,
        help="Path to text file with order wavelength ranges (for manual mode).",
    )
    parser.add_argument(
        "-output_dir",
        type=str,
        default="sim_data",
        help="Directory for simulated FITS outputs (default: sim_data; auto-overwritten).",
    )

    # Observation parameters
    parser.add_argument("-num_obs", type=int, default=10, help="Number of observations to generate.")
    parser.add_argument("-vel_list", type=str, default=None, help="List of RVs (m/s) for each observation.")
    parser.add_argument("-rv_const", type=float, default=None, help="Constant RV (m/s) for all observations.")
    parser.add_argument("-date_list", type=str, default=None, help="List of observation dates as ISO strings.")
    parser.add_argument("-time_step", type=str, default="5d0h", help="Time spacing (e.g. '3d0h').")
    parser.add_argument("-start_date", type=str, default="2025-02-15T00:00:00", help="ISO start date for uniform schedule.")
    parser.add_argument("-years", type=float, default=None, help="Optional total time span in years (overrides -time_step).")

    # Instrumental profile
    parser.add_argument("-ip_width", type=str, default="[1.80, 2.20]", help="IP sigma in km/s: scalar, [low, high] range, or list.")
    parser.add_argument("-ip_type", type=str, default="gaussian", choices=["gaussian", "bigaussian", "voigt"], help="IP profile type.")
    parser.add_argument("-asymmetry", type=float, default=0.0, help="Asymmetry factor (-1, 1) for bi-Gaussian IP.")
    parser.add_argument("-gamma", type=float, default=0.0, help="Lorentzian width (km/s) for Voigt IP.")

    # TLS / VIPER fidelity options
    parser.add_argument("-oversampling", type=int, default=1, help="Template oversampling factor (default: 1 per TLS manual).")
    parser.add_argument("-deg_wave", type=int, default=3, help="Wavelength polynomial degree (default: 3 per TLS manual).")
    parser.add_argument("-broaden_kms", type=float, default=5.0, help="Gaussian stellar broadening in km/s (0 = raw CSV).")
    parser.add_argument("-dv_ms", type=float, default=100.0, help="Internal FTS grid step in m/s (default: 100 matching inst_DEFAULT).")
    parser.add_argument("-snr", type=float, default=0.0, help="Optional photon-noise SNR (0 = noiseless).")
    parser.add_argument("-seed", type=int, default=20261224, help="RNG seed for reproducibility.")
    parser.add_argument("-sim_mode", choices=["matched", "indep"], default="matched", help="'matched' (VIPER FTS grid) or 'indep' (50 m/s fine grid).")
    parser.add_argument("-no_jitter_dates", action="store_true", help="Disable +/-2d jitter when using -years.")

    # Observatory location
    parser.add_argument("-site", type=str, default=None, help="Observatory name recognized by astropy (e.g. 'Keck').")
    parser.add_argument("-loc", type=str, default=None, help="Manual 'lat,lon,height' in deg,deg,m. Overrides -site.")

    # Additional flags
    parser.add_argument("-template", action="store_true", help="Write REST-frame template_viper_data_tpl.fits.")
    parser.add_argument("-add_noise", action="store_true", help="Add synthetic stellar activity RV jitter (m/s).")
    parser.add_argument("-save_truth", action="store_true", help="Save sim_truth.npz alongside outputs.")

    return parser


def _parse_vel_list(vel_list_str, rv_const, num_obs):
    """Parse RV values list matching ``num_obs``."""
    if vel_list_str is not None:
        parsed = ast.literal_eval(vel_list_str)
        if not isinstance(parsed, (list, tuple, np.ndarray)):
            raise ValueError(f"-vel_list must evaluate to a list of numbers, got {type(parsed).__name__}.")
        rv_values = [float(v) for v in parsed]
    elif rv_const is not None:
        rv_values = [float(rv_const)] * num_obs
    else:
        rv_values = np.linspace(-1000.0, 1000.0, num_obs, dtype=np.float64).tolist()

    if len(rv_values) != num_obs:
        raise ValueError(
            f"Length of velocity list ({len(rv_values)}) does not match number of observations ({num_obs})."
        )
    return rv_values


def _build_star_interpolator(star_wave, star_flux, broaden_kms):
    """Build a CubicSpline interpolator in ``ln(lambda)`` with optional Gaussian broadening."""
    log_sw = np.log(star_wave)
    if broaden_kms > 0.0:
        dv_csv = float(np.median(np.diff(star_wave) / star_wave[:-1])) * SPEED_OF_LIGHT_KMS
        if dv_csv <= 0.0:
            raise ValueError("Stellar spectrum wavelength grid must be strictly increasing.")
        lu = np.linspace(log_sw[0], log_sw[-1], len(star_wave), dtype=np.float64)
        fu = gaussian_filter1d(np.interp(lu, log_sw, star_flux), sigma=float(broaden_kms) / dv_csv)
        return CubicSpline(lu, fu)
    return CubicSpline(log_sw, star_flux)


def _clear_old_sim_fits(output_dir):
    """Remove stale simulated FITS files in ``output_dir`` before overwriting."""
    for pattern in ("simulated_viper_data_*.fits", OUTPUT_TEMPLATE_FILE):
        for old_path in glob.glob(os.path.join(output_dir, pattern)):
            os.remove(old_path)


def run_simulation(args):
    """Run the RV simulation based on parsed CLI arguments."""
    print(f"\n{'=' * 60}")
    print(f"RV SIMULATOR - MODE: {args.mode.upper()} ({args.sim_mode})")
    print(f"{'=' * 60}\n")

    if args.num_obs < 1:
        raise ValueError(f"-num_obs must be >= 1, got {args.num_obs}.")

    os.makedirs(args.output_dir, exist_ok=True)
    _clear_old_sim_fits(args.output_dir)

    rng = np.random.default_rng(args.seed)
    rng_noise = np.random.default_rng(args.seed + 1)
    rng_jitter = np.random.default_rng(args.seed + 2)

    # 1. Parse observation dates FIRST so NUM_OBS is finalized before validating vel_list / ip_width
    if args.date_list:
        obs_times = parse_date_list(args.date_list)
        num_obs = len(obs_times)
        print(f"Using explicit date_list with {num_obs} observations.")
    elif args.years is not None:
        if args.years <= 0:
            raise ValueError(f"-years must be positive, got {args.years}.")
        num_obs = args.num_obs
        t_start = parse_iso_utc_naive(args.start_date)
        span_days = float(args.years) * 365.25
        day_offsets = np.linspace(0.0, span_days, num_obs, dtype=np.float64)
        if not args.no_jitter_dates and num_obs > 1:
            day_offsets = np.clip(day_offsets + rng.uniform(-2.0, 2.0, num_obs), 0.0, span_days)
            day_offsets.sort()
        obs_times = [t_start + timedelta(days=float(d)) for d in day_offsets]
    else:
        num_obs = args.num_obs
        time_delta = parse_time_step(args.time_step)
        t_start = parse_iso_utc_naive(args.start_date)
        obs_times = [t_start + i * time_delta for i in range(num_obs)]

    # 2. Validate RV values against finalized num_obs
    rv_values = _parse_vel_list(args.vel_list, args.rv_const, num_obs)
    print(f"Observations: {num_obs} | RV range: [{min(rv_values):.3f}, {max(rv_values):.3f}] m/s")

    # 3. Load stellar spectrum and FTS iodine spectrum
    star_wave, star_flux = read_spectrum_csv(args.file)
    star_cs = _build_star_interpolator(star_wave, star_flux, args.broaden_kms)

    if args.mode == "default":
        order_ranges = DEFAULT_ORDER_RANGES
        if args.fts_file:
            fmt = infer_fts_format(args.fts_file)
            fts_wave, fts_flux = read_FTS_fits_auto(args.fts_file, fmt)
        else:
            fts_wave, fts_flux = read_FTS_fits()
        keep_empty = True
    elif args.mode == "auto":
        if not args.observed_spectrum:
            raise ValueError("Auto mode requires -observed_spectrum argument.")
        order_ranges = auto_detect_orders_from_fits(args.observed_spectrum)
        if args.fts_file:
            fmt = infer_fts_format(args.fts_file)
            fts_wave, fts_flux = read_FTS_fits_auto(args.fts_file, fmt)
        else:
            fts_wave, fts_flux = read_FTS_fits()
        keep_empty = False
    elif args.mode == "manual":
        if not args.orders_file:
            raise ValueError("Manual mode requires -orders_file argument.")
        order_ranges = read_orders_from_file(args.orders_file)
        if args.fts_file:
            fmt = infer_fts_format(args.fts_file)
            fts_wave, fts_flux = read_FTS_fits_auto(args.fts_file, fmt)
        else:
            fts_wave, fts_flux = read_FTS_fits()
        keep_empty = False
    else:
        raise ValueError(f"Unsupported mode: {args.mode!r}")

    order_ranges = filter_overlapping_orders(
        order_ranges, fts_wave, star_wave=star_wave, min_overlap=1.0, keep_empty=keep_empty
    )

    # 4. Observer location, target coordinates, and exposure time
    observer_location = get_observer_location(site=args.site, loc=args.loc)
    ra_hours = DEFAULT_RA_HOURS
    dec_deg = DEFAULT_DEC_DEG
    exptime = DEFAULT_EXPTIME

    if args.mode in ("auto", "manual") and args.observed_spectrum:
        if args.site is None and args.loc is None:
            fits_location = extract_location_from_fits(args.observed_spectrum)
            if fits_location is not None:
                observer_location = fits_location
        ra_hours, dec_deg, exptime = extract_target_and_exptime_from_fits(args.observed_spectrum)

    target = SkyCoord(ra=ra_hours * u.hourangle, dec=dec_deg * u.deg)
    geo = observer_location.geodetic
    tel_lat = float(geo.lat.to_value(u.deg))
    tel_lon = float(geo.lon.to_value(u.deg))
    tel_elev = float(geo.height.to_value(u.m))

    # 5. Parse IP widths
    ip_widths = parse_ip_width(args.ip_width, num_obs, rng=rng)
    ip_path = os.path.join(args.output_dir, "ip_widths.txt")
    np.savetxt(ip_path, ip_widths, fmt="%.6f")

    # 6. Build strictly fixed 2048-px/order curved TLS detector grids & REST template fluxes
    instrument_grids = create_instrument_grids(
        order_ranges,
        oversample_factor=1,
        default_pixels=POINTS_PER_ORDER,
        curved=True,
        deg_wave=args.deg_wave,
        keep_empty=keep_empty,
    )
    if not any(w.size > 1 for w, _ in instrument_grids):
        raise RuntimeError("Failed to create any valid instrument grids from order_ranges.")

    w_orders_fixed = []
    f_orders_rest = []
    for w_grid, _ in instrument_grids:
        w_orders_fixed.append(w_grid)
        if w_grid.size > 1:
            f_orders_rest.append(star_cs(np.log(w_grid)).astype(np.float64))
        else:
            f_orders_rest.append(np.array([1.0], dtype=np.float64))

    # 7. Precompute uniform FTS log-lambda grid and per-order convolution structures
    u_fts = np.log(fts_wave)
    step_ln = float(args.dv_ms) / SPEED_OF_LIGHT
    lnwave_j_full = np.arange(u_fts[0], u_fts[-1], step_ln, dtype=np.float64)
    spec_cell_j_full = np.interp(lnwave_j_full, u_fts, fts_flux)
    dx_j = float(lnwave_j_full[1] - lnwave_j_full[0])
    dv_j_kms = dx_j * SPEED_OF_LIGHT_KMS

    px = np.arange(POINTS_PER_ORDER, dtype=np.float64)
    pre = []
    first_valid_order = None
    for idx, (w_ord, f_ord) in enumerate(zip(w_orders_fixed, f_orders_rest)):
        if w_ord.size < 25:
            pre.append(None)
            continue
        if first_valid_order is None:
            first_valid_order = idx
        if args.sim_mode == "matched":
            os_fac = max(int(args.oversampling), 1)
            us = np.linspace(np.log(w_ord[0]), np.log(w_ord[-1]), os_fac * w_ord.size, dtype=np.float64)
            fs = CubicSpline(np.log(w_ord), np.nan_to_num(f_ord))(us)
            w_tpl = np.exp(us)
            lmin = max(w_ord[10], w_tpl[0], fts_wave[0])
            lmax = min(w_ord[-11], w_tpl[-1], fts_wave[-1])
            sj = slice(*np.searchsorted(lnwave_j_full, np.log([lmin, lmax])))
            pad = 200
            sj_ext = slice(max(0, sj.start - pad), min(len(lnwave_j_full), sj.stop + pad))
            flag_obs = np.zeros(len(w_ord), dtype=int)
            flag_obs[np.log(w_ord) < np.log(lmin) + step_ln] |= 1
            flag_obs[np.log(w_ord) > np.log(lmax) - step_ln] |= 1
            i_ok = np.where(flag_obs == 0)[0]
            if i_ok.size <= args.deg_wave:
                i_ok = np.arange(len(w_ord))
            xcen = float(np.nanmean(px[i_ok])) + 18.0
            fit_deg = min(args.deg_wave, max(1, i_ok.size - 1))
            coeff_wave = np.polyfit(px[i_ok] - xcen, w_ord[i_ok], fit_deg)[::-1]
            lnwave_obs = np.log(np.polyval(coeff_wave[::-1], px - xcen))
            pre.append({
                "ln_w_tpl": np.log(w_tpl),
                "fs": fs,
                "lnwave_j": lnwave_j_full[sj_ext],
                "spec_cell_j": spec_cell_j_full[sj_ext],
                "lnwave_obs": lnwave_obs,
            })
        else:
            step_fine = 50.0 / SPEED_OF_LIGHT
            lnwave_fine = np.arange(np.log(w_ord[0]) - 2e-4, np.log(w_ord[-1]) + 2e-4, step_fine, dtype=np.float64)
            pre.append({
                "lnwave_fine": lnwave_fine,
                "fts_fine": np.interp(lnwave_fine, u_fts, fts_flux),
                "dv_fine_kms": step_fine * SPEED_OF_LIGHT_KMS,
                "half_fine": 2 * VIPER_IP_HALF_SIZE,
                "lnwave_det": np.log(w_ord),
            })

    # 8. Main simulation loop (default astropy builtin ephemeris + EXP/2 midtime matching inst_DEFAULT.py)
    t0 = obs_times[0]
    times_s = np.array([(ot - t0).total_seconds() for ot in obs_times], dtype=np.float64)
    day_offsets_out = times_s / 86400.0
    barycorr_values = []
    rv_total_out = []

    diag_path = os.path.join(args.output_dir, "barycorr_flux_check.txt")
    with open(diag_path, "w", encoding="utf-8") as diag_file:
        diag_file.write("# idx barycorr_ms flux_median_order0\n")

        for i in range(num_obs):
            obs_time = obs_times[i]
            date_obs_str = obs_time.isoformat(timespec="milliseconds")
            obstime = Time(date_obs_str, format="isot", scale="utc") + (exptime / 2.0) * u.s

            barycorr = target.radial_velocity_correction(obstime=obstime, location=observer_location)
            barycorr_ms = float(barycorr.to(u.m / u.s).value)
            barycorr_values.append(barycorr_ms)

            rv_activity = simulate_stellar_rv(times_s, i, rng=rng_jitter) if args.add_noise else 0.0
            total_rv = rv_values[i] + rv_activity
            rv_total_out.append(total_rv)

            # Exact VIPER Doppler law: lambda_obs = lambda_rest * exp(rv/c) / (1 + berv/c)
            shift_rv = total_rv / SPEED_OF_LIGHT
            shift_berv = np.log(1.0 + barycorr_ms / SPEED_OF_LIGHT)
            ip_width = float(ip_widths[i])

            ip_kernel = build_ip_kernel(
                dv_kms=dv_j_kms,
                width_kms=ip_width,
                ip_type=args.ip_type,
                asymmetry=args.asymmetry,
                gamma_kms=args.gamma,
                half_bins=VIPER_IP_HALF_SIZE,
            )

            flux_orders_final = []
            for o_idx, info in enumerate(pre):
                if info is None:
                    flux_orders_final.append(f_orders_rest[o_idx])
                    continue

                if args.sim_mode == "matched":
                    star_j = np.interp(info["lnwave_j"] - shift_rv, info["ln_w_tpl"] - shift_berv, info["fs"])
                    sj_eff = np.convolve(ip_kernel, star_j * info["spec_cell_j"], mode="valid")
                    f_out = np.interp(
                        info["lnwave_obs"],
                        info["lnwave_j"][VIPER_IP_HALF_SIZE:-VIPER_IP_HALF_SIZE],
                        sj_eff,
                    )
                else:
                    half_f = info["half_fine"]
                    star_fine = star_cs(info["lnwave_fine"] - shift_rv + shift_berv)
                    ip_fine = build_ip_kernel(
                        dv_kms=info["dv_fine_kms"],
                        width_kms=ip_width,
                        ip_type=args.ip_type,
                        asymmetry=args.asymmetry,
                        gamma_kms=args.gamma,
                        half_bins=half_f,
                    )
                    conv_fine = np.convolve(ip_fine, star_fine * info["fts_fine"], mode="valid")
                    f_out = np.interp(info["lnwave_det"], info["lnwave_fine"][half_f:-half_f], conv_fine)

                if args.snr > 0.0:
                    f_out = f_out + rng_noise.normal(0.0, np.maximum(f_out, 1.0) / float(args.snr))

                flux_orders_final.append(f_out.astype(np.float64))

            output_file = os.path.join(args.output_dir, OUTPUT_TEMPLATE.format(i + 1))
            write_default_fits(
                output_file,
                w_orders_fixed,
                flux_orders_final,
                date_obs_str,
                ra_hours=ra_hours,
                dec_deg=dec_deg,
                exptime=exptime,
                tel_lat=tel_lat,
                tel_lon=tel_lon,
                tel_elev=tel_elev,
            )

            flux_median = float(np.median(flux_orders_final[first_valid_order]))
            diag_file.write(f"{i} {barycorr_ms:.3f} {flux_median:.6e}\n")

    # 9. Write REST-frame template (no pre-shift hack; _tpl.fits required by viper_upstream/inst/template.py:82)
    if args.template:
        first_obs_time = obs_times[0]
        tpl_path = os.path.join(args.output_dir, OUTPUT_TEMPLATE_FILE)
        write_default_fits(
            tpl_path,
            w_orders_fixed,
            f_orders_rest,
            first_obs_time.isoformat(timespec="milliseconds"),
            ra_hours=ra_hours,
            dec_deg=dec_deg,
            exptime=exptime,
            tel_lat=tel_lat,
            tel_lon=tel_lon,
            tel_elev=tel_elev,
        )
        print(f"-> REST-frame template: {tpl_path}")

    if args.save_truth:
        truth_path = os.path.join(os.path.dirname(os.path.abspath(args.output_dir)), "sim_truth.npz")
        np.savez(
            truth_path,
            dates=np.array([ot.isoformat(timespec="milliseconds") for ot in obs_times]),
            days=day_offsets_out,
            berv_kms=np.asarray(barycorr_values, dtype=np.float64) / 1000.0,
            rv_true_ms=np.asarray(rv_total_out, dtype=np.float64),
            ip_true_kms=ip_widths,
        )
        print(f"-> Truth saved: {truth_path}")

    print(
        f"Done! Wrote {num_obs} float64 FITS files to '{args.output_dir}' "
        f"(BERV [{min(barycorr_values)/1000:.2f}, {max(barycorr_values)/1000:.2f}] km/s)."
    )


if __name__ == "__main__":
    main()
