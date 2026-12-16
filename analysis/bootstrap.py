#!/usr/bin/env python3
"""Paired cluster bootstrap of the Monte Carlo detection results (reviewer point 2).

    python3 analysis/bootstrap.py [results_dir] [replicates]

For every K, trials are resampled with replacement within each C/N0 level. A
trial is the unit of resampling because its four present and 28 absent PRN
searches share one received signal; HMX and FFT stay paired because both
searched the same trial. In each replicate the thresholds of both engines are
re-estimated from the resampled absent searches (P_fa = 1e-3), the P_d curves
are recomputed, and the C/N0 at which P_d reaches 0.5 and 0.9 is interpolated.
Reported: the difference HMX - FFT with its 95 % percentile interval.

The thresholds are also validated on independent data: they are estimated from
the even trials and the false-alarm rate is counted on the odd trials (and vice
versa), with Clopper-Pearson 95 % intervals.
"""
import csv
import math
import gzip
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
B = 2000
PFA = 1e-3


def load(path, rms):
    """arrays indexed [level, trial, prn] for each engine: stat, correct; present mask"""
    op = gzip.open if str(path).endswith(".gz") else open
    rows = {}
    with op(path, "rt") as f:
        for r in csv.DictReader(f):
            eng = r["backend"]
            if eng == "hmx" and int(float(r["rms"])) != rms:
                continue
            present = r["present"] == "1"
            ok = False
            if present:
                fbin = (float(r["true_hz"]) + 10000.0) / 250.0
                d = abs(int(r["tau"]) - float(r["true_tau"])) % 4096
                ok = abs(int(r["bin"]) - fbin) <= 1.0 and min(d, 4096 - d) <= 2.0
            rows[(float(r["cn0"]), int(r["trial"]), int(r["prn"]), eng)] = (present, float(r["stat"]), ok)
    levels = sorted({k[0] for k in rows})
    trials = sorted({k[1] for k in rows})
    S = {e: np.zeros((len(levels), len(trials), 32)) for e in ("fft", "hmx")}
    C = {e: np.zeros((len(levels), len(trials), 32), bool) for e in ("fft", "hmx")}
    P = np.zeros((len(levels), len(trials), 32), bool)
    for (c, t, prn, e), (pres, st, ok) in rows.items():
        i, j = levels.index(c), trials.index(t)
        S[e][i, j, prn - 1] = st
        C[e][i, j, prn - 1] = ok
        P[i, j, prn - 1] = pres
    return np.array(levels), S, C, P


def cross(levels, pd, target):
    for i in range(1, len(levels)):
        if pd[i - 1] < target <= pd[i]:
            return levels[i - 1] + (target - pd[i - 1]) * (levels[i] - levels[i - 1]) / (pd[i] - pd[i - 1])
    return np.nan


def curves(levels, S, C, P, idx):
    """C/N0 at Pd 0.5 / 0.9 per engine for trial index array idx[level, n]"""
    out = {}
    for e in ("fft", "hmx"):
        s = np.take_along_axis(S[e], idx[:, :, None], axis=1)
        c = np.take_along_axis(C[e], idx[:, :, None], axis=1)
        p = np.take_along_axis(P, idx[:, :, None], axis=1)
        thr = np.quantile(s[~p], 1.0 - PFA, method="higher")
        det = (s > thr) & c & p
        pd = det.sum(axis=(1, 2)) / p.sum(axis=(1, 2))
        out[e] = (cross(levels, pd, 0.5), cross(levels, pd, 0.9), thr)
    return out


def binom_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p), summed in log space (k is small here)"""
    if k < 0:
        return 0.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    return min(1.0, sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                                 + i * math.log(p) + (n - i) * math.log1p(-p)) for i in range(k + 1)))


def clopper(k, n, a=0.05):
    """exact (Clopper-Pearson) interval by bisection on the binomial CDF"""
    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else solve(lambda p: (1 - binom_cdf(k - 1, n, p)) - a / 2 < 0 and 1 or -1)
    upper = 1.0 if k == n else solve(lambda p: binom_cdf(k, n, p) - a / 2)
    return lower, upper


def main():
    global RES, B
    if len(sys.argv) > 1:
        RES = Path(sys.argv[1])
    if len(sys.argv) > 2:
        B = int(sys.argv[2])
    rng = np.random.default_rng(1)
    cases = [(f"roc_K{K}.csv", 32, f"K={K}, rho=32") for K in (1, 5, 20)]
    cases += [("rms_K5.csv", r, f"K=5, rho={r}") for r in (4, 8, 16, 32, 48, 64)]
    cases += [("rms_low_K5.csv", r, f"K=5, rho={r}") for r in (1, 2)]
    print("| case | dC/N0 at Pd=0.5 (dB) [95% CI] | dC/N0 at Pd=0.9 (dB) [95% CI] |")
    print("| --- | ---: | ---: |")
    for name, rms, label in cases:
        path = RES / "eval" / name
        if not path.exists():
            path = Path(str(path) + ".gz")
        if not path.exists():
            continue
        levels, S, C, P = load(path, rms)
        nl, nt = S["fft"].shape[:2]
        base = curves(levels, S, C, P, np.tile(np.arange(nt), (nl, 1)))
        d = np.empty((B, 2))
        for b in range(B):
            idx = rng.integers(0, nt, size=(nl, nt))
            r = curves(levels, S, C, P, idx)
            d[b] = [r["hmx"][0] - r["fft"][0], r["hmx"][1] - r["fft"][1]]
        pt = [base["hmx"][0] - base["fft"][0], base["hmx"][1] - base["fft"][1]]
        ci = np.nanpercentile(d, [2.5, 97.5], axis=0)
        print(f"| {label} | {pt[0]:+.3f} [{ci[0, 0]:+.3f}, {ci[1, 0]:+.3f}] | "
              f"{pt[1]:+.3f} [{ci[0, 1]:+.3f}, {ci[1, 1]:+.3f}] |")
    print("\nThreshold validation (P_fa target 1e-3): thresholds estimated on one half of the trials (even or odd),")
    print("false alarms counted on the absent-PRN searches of the other half; both halves pooled. The 95 % interval")
    print("resamples whole test trials (cluster bootstrap, 4000 replicates), so the 28 absent searches of a trial")
    print("stay together; the Clopper-Pearson interval, which assumes independent searches, is shown for comparison.")
    print("| K | engine | thresholds (even / odd half) | false alarms / absent searches | P_fa | 95% CI, trial bootstrap | 95% CI, Clopper-Pearson |")
    print("| --- | --- | ---: | ---: | ---: | --- | --- |")
    rng2 = np.random.default_rng(7)
    for K in (1, 5, 20):
        path = RES / "eval" / f"roc_K{K}.csv.gz"
        if not path.exists():
            path = RES / "eval" / f"roc_K{K}.csv"
        levels, S, C, P = load(path, 32)
        nt = S["fft"].shape[1]
        for e in ("fft", "hmx"):
            thr_est, fa_tr, n_tr = [], [], []  # per test trial (level, trial) counts
            for a, b in ((0, 1), (1, 0)):
                ia, ib = np.arange(a, nt, 2), np.arange(b, nt, 2)
                thr = np.quantile(S[e][:, ia][~P[:, ia]], 1 - PFA, method="higher")
                thr_est.append(thr)
                sb, pb = S[e][:, ib], P[:, ib]
                fa_tr.append(((sb > thr) & ~pb).sum(axis=2).ravel())
                n_tr.append((~pb).sum(axis=2).ravel())
            fa_tr, n_tr = np.concatenate(fa_tr), np.concatenate(n_tr)
            fa, n = int(fa_tr.sum()), int(n_tr.sum())
            reps = []
            for _ in range(4000):
                i = rng2.integers(0, len(fa_tr), size=len(fa_tr))
                reps.append(fa_tr[i].sum() / n_tr[i].sum())
            blo, bhi = np.percentile(reps, [2.5, 97.5])
            lo, hi = clopper(fa, n)
            print(f"| {K} | {e} | {thr_est[0]:.3f} / {thr_est[1]:.3f} | {fa} / {n} | {fa / n:.2e} | "
                  f"[{blo:.1e}, {bhi:.1e}] | [{lo:.1e}, {hi:.1e}] |")

if __name__ == "__main__":
    main()
