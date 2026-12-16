#!/usr/bin/env python3
"""Monte Carlo of the chip-rate HMX kernel at 8 MHz (outchip8/mc/roc_K*.csv, N = 8000, 8 phases, grid 21 x 500 Hz from -5 kHz) against the FFTW
single-precision search on the same samples: C/N0 at Pd = 0.5 / 0.9 (Pfa 1e-3), paired cluster bootstrap of the
difference (trials resampled, thresholds re-estimated, 2000 replicates), statistic ratio, and the Pd curves.
Uses curves() of bootstrap.py.
    python3 mc_chip8.py [--results DIR] [--hailo] [fig_out.pdf]
        default: results/outchip8/mc/roc_K{1,5,20}.csv (HMX); --hailo: results/hailo/outp/mc/roc_K*_hailo.csv,
        where the "hmx" rows hold the Hailo-8 statistics (mc_merge_hailo.py)
Correct detection: bin within one bin and code phase within half a chip (N / 1023 / 2 samples) of the truth."""
import argparse, csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap as bs

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(Path(__file__).resolve().parents[1] / "results"))
ap.add_argument("--hailo", action="store_true")
ap.add_argument("fig", nargs="?")
args = ap.parse_args()

FMIN, STEP = -5000.0, 500.0
N = 8000
TOL = N / 1023 / 2

def load(path):
    rows = {}
    for r in csv.DictReader(open(path)):
        if r["backend"] == "hmx" and int(float(r["rms"])) != 32: continue
        present = r["present"] == "1"; ok = False
        if present:
            fbin = (float(r["true_hz"]) - FMIN) / STEP
            d = abs(int(r["tau"]) - float(r["true_tau"])) % N
            ok = abs(int(r["bin"]) - fbin) <= 1.0 and min(d, N - d) <= TOL
        rows[(float(r["cn0"]), int(r["trial"]), int(r["prn"]), r["backend"])] = (present, float(r["stat"]), ok)
    levels = sorted({k[0] for k in rows}); trials = sorted({k[1] for k in rows})
    S = {e: np.zeros((len(levels), len(trials), 32)) for e in ("fft", "hmx")}
    C = {e: np.zeros((len(levels), len(trials), 32), bool) for e in ("fft", "hmx")}
    P = np.zeros((len(levels), len(trials), 32), bool)
    for (c, t, prn, e), (pres, st, ok) in rows.items():
        i, j = levels.index(c), trials.index(t)
        S[e][i, j, prn - 1] = st; C[e][i, j, prn - 1] = ok; P[i, j, prn - 1] = pres
    return np.array(levels), S, C, P

rng = np.random.default_rng(1)
res = {}
print("| K | FFT Pd=0.5 | FFT Pd=0.9 | HMX Pd=0.5 | HMX Pd=0.9 | diff at 0.9 [95% CI] | undefined | ratio HMX/FFT | FA fft / hmx (absent) |")
print("| ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |")
for K in (1, 5, 20):
    p = Path(args.results) / (f"hailo/outp/mc/roc_K{K}_hailo.csv" if args.hailo else f"outchip8/mc/roc_K{K}.csv")
    if not p.exists(): continue
    levels, S, C, P = load(p)
    nl, nt = S["fft"].shape[:2]
    base = bs.curves(levels, S, C, P, np.tile(np.arange(nt), (nl, 1)))
    d = []
    for b in range(2000):
        r = bs.curves(levels, S, C, P, rng.integers(0, nt, size=(nl, nt)))
        d.append(r["hmx"][1] - r["fft"][1])
    d = np.array(d); und = int(np.isnan(d).sum()); lo, hi = np.nanpercentile(d, [2.5, 97.5])
    ratio = (S["hmx"][P] / S["fft"][P])
    fa = [int(((S[e] > base[e][2]) & ~P).sum()) for e in ("fft", "hmx")]
    print(f"| {K} | {base['fft'][0]:.2f} | {base['fft'][1]:.2f} | {base['hmx'][0]:.2f} | {base['hmx'][1]:.2f} | "
          f"{base['hmx'][1]-base['fft'][1]:+.2f} [{lo:+.2f}, {hi:+.2f}] | {und} | {ratio.mean():.4f} ± {ratio.std():.3f} | "
          f"{fa[0]} / {fa[1]} ({int((~P).sum())}) |")
    pd = {}
    for e in ("fft", "hmx"):
        det = (S[e] > base[e][2]) & C[e] & P
        pd[e] = det.sum(axis=(1, 2)) / P.sum(axis=(1, 2))
    res[K] = (levels, pd)
if args.fig and res:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e3e3e3", "legend.frameon": False})
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for K, (lv, pd) in res.items():
        ax.plot(lv, pd["fft"], "-", color="#555555", lw=1.2, label="FFT, single precision" if K == 1 else None)
        ax.plot(lv, pd["hmx"], "o", color="#c8602a", ms=3.2, mfc="none", label="circulant, chip rate (HMX, int8)" if K == 1 else None)
        i = int(np.argmin(np.abs(pd["fft"] - 0.5))); ax.text(lv[i] + 0.4, 0.45, f"K = {K}", fontsize=7.5)
    ax.axhline(0.9, color="#bbbbbb", lw=0.8, ls=":")
    ax.set_xlabel("C/N0 (dB-Hz)"); ax.set_ylabel("Detection probability")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7)
    fig.tight_layout(); fig.savefig(args.fig); print("figure", args.fig)
