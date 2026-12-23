#!/usr/bin/env python3
"""
Checks VIPER output FITS (default: clean_tls_rvo_par.fits) for:
  1. Order-by-order RV accuracy (true RV = 100 m/s)
  2. Year 1 / Year 2 / Year 3 overlay correlations vs BERV (r12, r13, lag1)
  3. Saves 2x2 diagnostic plots for Orders 19, 20, 21.
"""
import os
import sys
import numpy as np
from scipy import stats
from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
fits_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "clean_tls_rvo_par.fits")
truth = np.load(os.path.join(HERE, "sim_truth.npz"), allow_pickle=True)
ip_true = truth["ip_true_kms"]


def yr_pair_corr(berv, days, y, d1, d2, d3, d4):
    m1 = (days >= d1) & (days < d2)
    m2 = (days >= d3) & (days < d4)
    p1, p2 = [], []
    for bb, yy in zip(berv[m1], y[m1]):
        j = np.argmin(np.abs(berv[m2] - bb))
        if abs(berv[m2][j] - bb) < 0.35:
            p1.append(yy)
            p2.append(y[m2][j])
    return stats.pearsonr(p1, p2)[0] if len(p1) >= 10 else np.nan


with fits.open(fits_path) as h:
    obs, par = h[1].data, h[2].data

days = obs["BJD"] - obs["BJD"].min()
berv = obs["BERV"]
print(f"File: {fits_path}")
print(f"N={len(obs)} | span={days.max():.1f} d | BERV=[{berv.min():.2f}, {berv.max():.2f}] km/s")
print(f"Combined RV: {np.mean(obs['RV']):.6f} ± {np.std(obs['RV']):.3e} m/s | max|RV-100|={np.max(np.abs(obs['RV']-100)):.3e} m/s")

for o in [int(x) for x in np.unique(par["order"])]:
    m = par["order"] == o
    rv_o = par["rv"][m]
    print(f"\n--- Order {o} | rv: {np.mean(rv_o):.6f} ± {np.std(rv_o):.3e} m/s | med(prms)={np.median(par['prms'][m]):.3e}% ---")
    print(f"  {'param':6s} {'ptp':>10s} {'r(BERV)':>8s} {'rLag1':>7s} {'r(Y1,Y2)':>9s} {'r(Y1,Y3)':>9s}")
    for col in [c for c in ["rv", "wave0", "wave1", "wave2", "wave3", "norm0", "norm1", "bkg0"] if c in par.names]:
        y = par[col][m]
        if np.std(y) == 0:
            print(f"  {col:6s}   CONSTANT")
            continue
        rB = stats.pearsonr(berv, y)[0]
        ys = y[np.argsort(berv)]
        rlag = stats.pearsonr(ys[:-1], ys[1:])[0]
        r12 = yr_pair_corr(berv, days, y, 0, 365.25, 365.25, 730.5)
        r13 = yr_pair_corr(berv, days, y, 0, 365.25, 730.5, 1100.0)
        print(f"  {col:6s} {np.ptp(y):10.3e} {rB:+8.4f} {rlag:+7.4f} {r12:+9.4f} {r13:+9.4f}")

    # Save 3-year overlay plot per order
    m1, m2, m3 = days < 365.25, (days >= 365.25) & (days < 730.5), days >= 730.5
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), sharex=True)
    fig.suptitle(f"Order {o}: 3-Year Overlay vs BERV (N={len(obs)})", fontsize=13, fontweight="bold")
    p4 = "wave2" if "wave2" in par.names else "norm1"
    for col, lbl, ref, ax in [
        ("rv", "RV - 100 [m/s]", 100.0, axes[0, 0]),
        ("wave0", "wave0 - mean [Å]", np.mean(par["wave0"][m]), axes[0, 1]),
        ("wave1", "wave1 - mean [Å/px]", np.mean(par["wave1"][m]), axes[1, 0]),
        (p4, f"{p4} - mean", np.mean(par[p4][m]), axes[1, 1]),
    ]:
        y = par[col][m] - ref
        ys = y[np.argsort(berv)]
        rlag = stats.pearsonr(ys[:-1], ys[1:])[0] if np.std(y) > 0 else 0.0
        r12 = yr_pair_corr(berv, days, y, 0, 365.25, 365.25, 730.5) if np.std(y) > 0 else 0.0
        r13 = yr_pair_corr(berv, days, y, 0, 365.25, 730.5, 1100.0) if np.std(y) > 0 else 0.0
        ax.scatter(berv[m1], y[m1], color="#1f77b4", marker="o", s=28, alpha=0.8, edgecolors="k", linewidth=0.3, label="Year 1")
        ax.scatter(berv[m2], y[m2], color="#d62728", marker="x", s=34, alpha=0.85, linewidth=1.1, label="Year 2")
        ax.scatter(berv[m3], y[m3], color="#2ca02c", marker="^", s=26, alpha=0.75, label="Year 3")
        ax.set_title(f"{lbl} | ptp={np.ptp(y):.2e} | r12={r12:+.3f}, r13={r13:+.3f}, lag1={rlag:+.3f}", fontsize=9.6)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(fontsize=8)
    axes[1, 0].set_xlabel("BERV [km/s]")
    axes[1, 1].set_xlabel("BERV [km/s]")
    plt.tight_layout()
    out_png = os.path.join(HERE, f"order{o}_3yr_overlay.png")
    plt.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"  Saved {out_png}")
