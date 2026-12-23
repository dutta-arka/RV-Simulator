# Clean TLS RV Simulator (`RV-Simulator`)

Standalone radial-velocity (RV) simulator matching the **VIPER Manual TCES/TLS standard** (Section 7.4.2, p. 29):

- Fixed `2048 px/order` curved TLS echelle grids (`float64` / FITS `format='D'`)
- Exact VIPER Doppler law: `lambda_obs = lambda_rest * exp(rv / c) / (1 + berv / c)`
- Default astropy `builtin` ephemeris + `EXP/2` midtime matching `inst_DEFAULT.py`
- Clean REST-frame template: `template_viper_data_tpl.fits`
- Non-zero-padded science outputs: `simulated_viper_data_1.fits`, ..., `simulated_viper_data_N.fits`
- Exact Keplerian orbit solver (`ecc > 0`) in `rv_simulator.core.keplerian`

## Setup

```bash
conda activate viper
pip install -r requirements.txt
pip install -e .        # optional: install rv_simulator package locally
python3 -m unittest discover -s tests -v
```

## Quick Start

### 1. Default mode (synthetic CSV + TLS 2048-px orders)
```bash
python3 generator_simulation.py \
  -mode default \
  -file examples/sample_spectra/spectrum.csv \
  -num_obs 150 -years 3.0 -rv_const 100.0 \
  -ip_width "[1.80, 2.20]" -ip_type gaussian \
  -oversampling 1 -deg_wave 3 -broaden_kms 5.0 \
  -template -save_truth -output_dir sim_data
```

### 2. Auto mode (infer orders & header metadata from an observed FITS)
```bash
python3 generator_simulation.py \
  -mode auto -observed_spectrum obs.fits -fts_file FTS_default_TLS.fits \
  -num_obs 3 -vel_list "[100,200,300]" -template
```

### 3. Manual mode (user-provided order ranges text file)
```bash
python3 generator_simulation.py \
  -mode manual -orders_file my_orders.txt -fts_file FTS_default_TLS.fits \
  -num_obs 3 -vel_list "[100,200,300]" -template
```

## Key CLI Arguments

| Argument | Description |
|---|---|
| `-mode` | `default`, `auto`, or `manual` |
| `-file` | Synthetic stellar spectrum CSV (`wave`/`wavelength`, `flux`) |
| `-observed_spectrum` | Observed FITS file (for `auto`/`manual` modes) |
| `-orders_file` | Text file of order wavelength ranges (`manual` mode) |
| `-fts_file` | Custom FTS iodine cell FITS (default: `FTS_default_TLS.fits`) |
| `-num_obs` | Number of observations to generate |
| `-vel_list` | List of RV shifts in m/s, e.g. `"[100,200,300]"` |
| `-rv_const` | Constant RV shift in m/s for all epochs |
| `-date_list` | Explicit list of ISO UTC timestamps |
| `-time_step` | Uniform spacing, e.g. `'3d0h'` |
| `-years` | Total time span in years (overrides `-time_step`) |
| `-ip_width` | IP width in km/s: scalar, `[low, high]`, or list |
| `-ip_type` | `gaussian`, `bigaussian`, or `voigt` |
| `-asymmetry`, `-gamma` | Asymmetry (`bigaussian`) / Lorentzian width (`voigt`) |
| `-oversampling` | Template oversampling factor (default: `1`) |
| `-deg_wave` | Wavelength polynomial degree (default: `3`) |
| `-broaden_kms` | Stellar Gaussian broadening in km/s (default: `5.0`) |
| `-snr` | Photon-noise SNR per pixel (`0` = noiseless) |
| `-add_noise` | Add synthetic stellar RV jitter (1.5 m/s Gaussian) |
| `-site` / `-loc` | Observatory name (e.g. `'Keck'`) or `'lat,lon,elev'` |
| `-template` | Write REST-frame `template_viper_data_tpl.fits` |
| `-save_truth` | Save `sim_truth.npz` alongside outputs |
| `-output_dir` | Output directory (default: `sim_data`; auto-overwritten) |

## Running VIPER on Simulated Data

Using the TLS manual settings (`deg_norm=3`, `deg_wave=3`, `deg_bkg=1`, `iphs=70`, `kapsig=4.5`, `oversampling=1`):

```bash
python3 ../viper_upstream/viper.py \
  "sim_data/simulated_viper_data_*.fits" \
  "sim_data/template_viper_data_tpl.fits" \
  -inst DEFAULT -fts FTS_default_TLS.fits \
  -nset :150 -oset 19:22 -telluric none \
  -deg_norm 3 -deg_wave 3 -deg_bkg 1 \
  -ip g -iphs 70 -kapsig 4.5 -tsig 1 \
  -oversampling 1 -output_format fits -tag clean_tls

# Verify constant-RV accuracy & BERV correlations
python3 check_results.py clean_tls_rvo_par.fits
```

> **Note:** VIPER extracts RVs (`BJD`, `RV`, `e_RV`) and per-order fit parameters; it does not include a Keplerian orbit fitter or planet-mass tool. Use a periodogram/Keplerian script (see below) on the output `*_rvo_par.fits`.

## Planet Injection–Recovery Example

```bash
# 1. Generate 100 obs over 170 d (8.79 M_earth, 0.88 M_sun, P=74 d, e=0.1, SNR=3000)
python3 stress_test_planet1.py generate

# 2. Run VIPER on sim_data/ with -tag planet1
python3 ../viper_upstream/viper.py \
  "sim_data/simulated_viper_data_*.fits" \
  "sim_data/template_viper_data_tpl.fits" \
  -inst DEFAULT -fts FTS_default_TLS.fits \
  -nset :100 -oset 19:22 -telluric none \
  -deg_norm 3 -deg_wave 3 -deg_bkg 1 \
  -ip g -iphs 70 -kapsig 4.5 -tsig 1 \
  -oversampling 1 -output_format fits -tag planet1

# 3. Recover P, K, e, omega, t0, m*sin(i) and plot residuals vs. BERV
python3 stress_test_planet1.py analyze
```
