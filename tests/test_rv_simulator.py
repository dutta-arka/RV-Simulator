"""Unit and integration tests for the clean TLS ``rv_simulator`` package."""

import os
import sys
import tempfile
import unittest
from datetime import datetime

import numpy as np
from astropy.io import fits

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import rv_simulator  # noqa: E402
from rv_simulator.cli import main as cli_main  # noqa: E402
from rv_simulator.core.convolution import (  # noqa: E402
    build_ip_kernel,
    convolve_IP_on_uniform_grid,
    create_curved_order_grid,
    create_instrument_grids,
)
from rv_simulator.core.doppler import apply_rv_shift, simulate_stellar_rv  # noqa: E402
from rv_simulator.core.keplerian import (  # noqa: E402
    calculate_keplerian_rv,
    simulate_planetary_system,
    solve_kepler,
)
from rv_simulator.io.config_parser import config_to_cli_args, load_config  # noqa: E402
from rv_simulator.io.fits_handler import (  # noqa: E402
    auto_detect_orders_from_fits,
    infer_fts_format,
    read_FTS_fits,
    read_FTS_fits_auto,
    write_default_fits,
)
from rv_simulator.io.spectrum_reader import read_orders_from_file, read_spectrum_csv  # noqa: E402
from rv_simulator.utils.helpers import (  # noqa: E402
    filter_overlapping_orders,
    parse_date_list,
    parse_ip_width,
    parse_iso_utc_naive,
    parse_time_step,
)
from rv_simulator.utils.location import extract_location_from_fits  # noqa: E402


class TestCorePhysics(unittest.TestCase):
    def test_solve_kepler_high_ecc(self):
        M = np.linspace(0.0, 2.0 * np.pi, 50, endpoint=False)
        for ecc in (0.0, 0.5, 0.9, 0.99, 0.999):
            E = solve_kepler(M, ecc)
            resid = np.max(np.abs(E - ecc * np.sin(E) - M))
            self.assertLess(resid, 1e-12, f"ecc={ecc} residual={resid}")
        self.assertEqual(len(solve_kepler([], 0.5)), 0)

    def test_keplerian_rv_and_system(self):
        t = np.linspace(0.0, 100.0, 25)
        rv = calculate_keplerian_rv(t, period=50.0, K=12.5, ecc=0.4, omega=35.0, t0=5.0)
        self.assertEqual(rv.shape, t.shape)
        self.assertTrue(np.all(np.isfinite(rv)))
        obs_times = parse_date_list([f"2025-02-{i+1:02d}T00:00:00" for i in range(10)])
        rv_sys = simulate_planetary_system(1.0, "300.0,10.0,0.15,88.0;8.0,60.0,0.2,89.0", obs_times)
        self.assertEqual(len(rv_sys), 10)
        self.assertTrue(np.all(np.isfinite(rv_sys)))

    def test_doppler_and_jitter(self):
        w = np.array([5000.0, 5500.0])
        shifted = apply_rv_shift(w, 100.0)
        self.assertTrue(np.all(shifted > w))
        rng = np.random.default_rng(42)
        times_s = np.array([0.0, 3600.0, 86400.0])
        vals = [simulate_stellar_rv(times_s, i, rng=rng) for i in range(len(times_s))]
        self.assertTrue(all(np.isfinite(v) for v in vals))

    def test_ip_kernels_and_narrow_curved_grid(self):
        for ip_type, asym, gamma in [
            ("gaussian", 0.0, 0.0),
            ("bigaussian", 0.4, 0.0),
            ("voigt", 0.0, 0.8),
        ]:
            k = build_ip_kernel(0.1, 2.0, ip_type=ip_type, asymmetry=asym, gamma_kms=gamma)
            self.assertAlmostEqual(float(np.sum(k)), 1.0, places=12)
        # Narrow order (1.5 A wide) must remain strictly monotonic under deg_wave=3
        w_narrow = create_curved_order_grid(5321.0, 5322.5, n_pixels=2048, deg_wave=3)
        self.assertEqual(w_narrow.size, 2048)
        self.assertTrue(np.all(np.diff(w_narrow) > 0.0))

        # Convolution wrapper
        flux = np.ones(400, dtype=np.float64)
        out = convolve_IP_on_uniform_grid(flux, 1e-6, 2.0, ip_type="gaussian")
        self.assertEqual(out.size, 400 - 2 * 70)
        np.testing.assert_allclose(out, 1.0, atol=1e-12)

        grids = create_instrument_grids([(5270.82, 5367.01)], default_pixels=2048, curved=True)
        self.assertEqual(grids[0][0].size, 2048)
        self.assertEqual(grids[0][0].dtype, np.float64)


class TestUtilsAndConfig(unittest.TestCase):
    def test_helpers_and_mixed_utc_timezones(self):
        ipw = parse_ip_width("[1.8, 2.2]", 4, rng=np.random.default_rng(0))
        self.assertEqual(len(ipw), 4)
        self.assertTrue(np.all((ipw >= 1.8) & (ipw <= 2.2)))
        self.assertEqual(parse_time_step("3d0h").total_seconds(), 3 * 86400.0)
        dates = parse_date_list("['2025-02-06T00:00:00Z', '2025-02-07T00:00:00+00:00']")
        self.assertEqual((dates[1] - dates[0]).total_seconds(), 86400.0)
        self.assertEqual(parse_iso_utc_naive("2025-02-15T00:00:00+00:00"), datetime(2025, 2, 15, 0, 0, 0))
        filt = filter_overlapping_orders([(4000, 4100), (5200, 5300)], np.array([5175.0, 6350.0]), keep_empty=True)
        self.assertEqual(filt[0], (0.0, 0.0))
        self.assertEqual(filt[1], (5200.0, 5300.0))

    def test_obsgeo_b_sitelon_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "obs.fits")
            hdr = fits.Header()
            hdr["OBSGEO-B"] = -24.6
            hdr["SITELON"] = -70.4
            hdr["OBSGEO-H"] = 2648.0
            fits.PrimaryHDU(header=hdr).writeto(path, overwrite=True)
            loc = extract_location_from_fits(path)
            self.assertIsNotNone(loc)
            self.assertAlmostEqual(loc.geodetic.lat.deg, -24.6, places=4)
            self.assertAlmostEqual(loc.geodetic.lon.deg, -70.4, places=4)

    def test_yaml_config_and_files_schema(self):
        yaml_path = os.path.join(_ROOT, "examples", "planet_configs", "many_planet.yaml")
        cfg = load_config(yaml_path)
        self.assertIn("simulation", cfg)
        cli_args = config_to_cli_args(cfg)
        self.assertIsInstance(cli_args, dict)
        self.assertIn("simulation", cli_args)
        self.assertIn("files", cli_args)
        self.assertEqual(cli_args["num_obs"], 11)
        self.assertEqual(cli_args["simulation"]["spectrum_file"], "examples/sample_spectra/spectrum.csv")


class TestIOAndCLIModes(unittest.TestCase):
    def test_sample_assets_and_fts_readers(self):
        csv_path = os.path.join(_ROOT, "examples", "sample_spectra", "spectrum.csv")
        w, f = read_spectrum_csv(csv_path)
        self.assertEqual(w.size, 70000)
        self.assertTrue(np.all(np.diff(w) > 0))
        fts_path = os.path.join(_ROOT, "FTS_default_TLS.fits")
        fmt = infer_fts_format(fts_path)
        self.assertEqual(fmt["unit"], "angstrom")
        fw1, ff1 = read_FTS_fits(fts_path)
        fw2, ff2 = read_FTS_fits_auto(fts_path, fmt)
        self.assertEqual(fw1.size, fw2.size)
        self.assertEqual(fw1.dtype, np.float64)

    def test_cli_default_auto_manual_and_flags(self):
        csv_path = os.path.join(_ROOT, "examples", "sample_spectra", "spectrum.csv")
        fts_path = os.path.join(_ROOT, "FTS_default_TLS.fits")
        with tempfile.TemporaryDirectory() as tmp:
            # 1. DEFAULT mode (gaussian, negative -loc, tz-aware -start_date, -template, -save_truth)
            out_def = os.path.join(tmp, "def")
            cli_main([
                "-mode", "default",
                "-file", csv_path,
                "-fts_file", fts_path,
                "-output_dir", out_def,
                "-num_obs", "3",
                "-vel_list", "[100,100,100]",
                "-start_date", "2025-02-15T00:00:00+00:00",
                "-loc", "-24.6268,-70.4045,2648.0",
                "-template",
                "-save_truth",
            ])
            f1 = os.path.join(out_def, "simulated_viper_data_1.fits")
            f2 = os.path.join(out_def, "simulated_viper_data_2.fits")
            ftpl = os.path.join(out_def, "template_viper_data_tpl.fits")
            self.assertTrue(os.path.exists(f1) and os.path.exists(f2) and os.path.exists(ftpl))
            with fits.open(f1) as h1, fits.open(f2) as h2:
                self.assertEqual(h1[19].columns["wave"].format, "D")
                self.assertEqual(h1[19].columns["flux"].format, "D")
                self.assertEqual(len(h1[19].data), 2048)
                self.assertEqual(float(np.max(np.abs(h1[19].data["wave"] - h2[19].data["wave"]))), 0.0)

            # 2. AUTO mode (voigt, indep, mixed UTC date_list)
            out_auto = os.path.join(tmp, "auto")
            cli_main([
                "-mode", "auto",
                "-observed_spectrum", f1,
                "-file", csv_path,
                "-fts_file", fts_path,
                "-output_dir", out_auto,
                "-vel_list", "[100,100]",
                "-date_list", "['2025-02-06T00:00:00Z', '2025-02-07T00:00:00+00:00']",
                "-ip_type", "voigt",
                "-gamma", "0.5",
                "-sim_mode", "indep",
                "-add_noise",
            ])
            self.assertTrue(os.path.exists(os.path.join(out_auto, "simulated_viper_data_2.fits")))
            self.assertEqual(len(auto_detect_orders_from_fits(f1)), 22)

            # 3. MANUAL mode (bigaussian, narrow 1.5 A order + normal TLS order)
            orders_txt = os.path.join(tmp, "orders.txt")
            with open(orders_txt, "w", encoding="utf-8") as fh:
                fh.write("# comment\n(5270.82, 5367.01)\n5321.0, 5322.5\n")
            self.assertEqual(len(read_orders_from_file(orders_txt)), 2)
            out_man = os.path.join(tmp, "manual")
            cli_main([
                "-mode", "manual",
                "-orders_file", orders_txt,
                "-file", csv_path,
                "-fts_file", fts_path,
                "-output_dir", out_man,
                "-num_obs", "2",
                "-vel_list", "[100,200]",
                "-ip_type", "bigaussian",
                "-asymmetry", "0.3",
                "-site", "Keck",
                "-template",
            ])
            self.assertTrue(os.path.exists(os.path.join(out_man, "simulated_viper_data_2.fits")))
            self.assertTrue(os.path.exists(os.path.join(out_man, "template_viper_data_tpl.fits")))

            # 4. write_default_fits helper sanity
            out_w = os.path.join(tmp, "direct.fits")
            write_default_fits(out_w, [np.array([5300.0, 5301.0])], [np.array([1.0, 0.9])], "2025-02-15T00:00:00.000")
            self.assertTrue(os.path.exists(out_w))

            # 5. Mismatched vel_list vs date_list raises ValueError
            with self.assertRaises(ValueError):
                cli_main([
                    "-file", csv_path,
                    "-fts_file", fts_path,
                    "-output_dir", os.path.join(tmp, "bad"),
                    "-date_list", "['2025-02-06T00:00:00', '2025-02-07T00:00:00']",
                    "-vel_list", "[100,200,300]",
                ])

    def test_package_exports(self):
        self.assertEqual(rv_simulator.POINTS_PER_ORDER, 2048)
        self.assertEqual(rv_simulator.OUTPUT_TEMPLATE, "simulated_viper_data_{}.fits")
        self.assertEqual(rv_simulator.OUTPUT_TEMPLATE_FILE, "template_viper_data_tpl.fits")


if __name__ == "__main__":
    unittest.main()
