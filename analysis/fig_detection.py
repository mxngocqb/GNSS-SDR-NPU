#!/usr/bin/env python3
"""Figures of the section "Detection sensitivity" (L1 C/A, 8 MHz, 21 Doppler bins), read from the raw logs:
  sens8.pdf    detection probability of PRN 1 in the Pocket SDR sensitivity test, both boards
  rec.pdf      C/N0 of all 32 PRNs on the public recording (segment at 10 s)
  mc_chip.pdf  Monte Carlo: detection probability, and difference to the FFT search with its 95% interval
    python3 analysis/fig_detection.py results figures      (about two minutes, for the bootstrap)
The intervals follow analysis/mc_chip8.py (seed 1, 2000 replicates)."""
import csv, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
rd = lambda *p: open(os.path.join(res, *p)).read()
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "legend.frameon": False})
OURS, OURS2, FOUR, POCK, INK = "#c8602a", "#7d3cc0", "#3461a8", "#555555", "#222222"   # Hexagon, Hailo-8 (circulant), four-step, FFT on the CPU

# ---------------------------------------------------------------- sens8.pdf
def sens(f):
    d, cur = {}, None
    for l in rd(f).split("\n"):
        m = re.match(r"out/(\w+) L1CA", l)
        if m: cur = d.setdefault(m.group(1), [])
        m = re.match(r"\s+C/N0\s+(\S+): Pd\s+(\S+)", l)
        if m: cur.append((float(m.group(1)), float(m.group(2))))
    return d
def cross(x, y, t):
    for i in range(1, len(x)):
        if y[i - 1] < t <= y[i]: return x[i - 1] + (t - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1])
    return np.nan
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.35), sharey=True)
for ax, title, f, npu in ((axs[0], "(a) QCS8550, Hexagon NPU", "qcs8550/sens8/sum.txt", "qnn"), (axs[1], "(b) Raspberry Pi 5 + Hailo-8", "rpi5/sens8/sum.txt", "hailo")):
    d = sens(f)
    for k, lab, col, mk in (("cpu", "Pocket SDR, CPU", POCK, "v"), (npu, "four-step DFT, NPU", FOUR, "^"), ("chip", "circulant, chip rate, NPU", OURS, "o")):
        x, y = zip(*d[k]); c = cross(x, y, 0.5); print("%-28s %-26s %.2f" % (title, lab, c))
        ax.plot(x, y, mk + "-", color=col, ms=3.6, lw=1.2, label="%.2f  %s" % (c, lab))
    ax.axhline(0.5, color="#999999", ls=":", lw=0.8); ax.set_xlim(31.7, 40.3); ax.set_xticks(range(32, 41)); ax.set_title(title, fontsize=8.5, loc="left")
    ax.set_xlabel("True $C/N_0$ (dB-Hz)"); ax.legend(loc="lower right", fontsize=6.8, title="$C/N_0$ at $P_d$ = 0.5 (dB-Hz)", title_fontsize=6.8, alignment="left", borderaxespad=0.2, handlelength=1.8)
axs[0].set_ylabel("Detection probability $P_d$"); fig.tight_layout(w_pad=1.6); fig.savefig(os.path.join(out, "sens8.pdf"))

# ---------------------------------------------------------------- rec.pdf
def acq(f): return {int(q[1]): (q[2] == "1", float(q[3])) for q in (l.split() for l in rd(f).split("\n")) if q and q[0] == "L1CA"}
S = [("Pocket SDR, CPU", acq("qcs8550/time8/t1/acq_cpu.txt"), POCK, "v", -0.24), ("circulant, Hexagon", acq("qcs8550/time8/t1/acq_chip.txt"), OURS, "o", 0.0), ("circulant, Hailo-8", acq("rpi5/prep2/t10_1.txt"), OURS2, "s", 0.24)]
fig, ax = plt.subplots(figsize=(7.0, 2.3))
ax.axhspan(28, 34, color="#f1f1f1", lw=0, zorder=0); ax.axhline(34, color="#777777", lw=0.9, ls="--", zorder=1)
for lab, d, col, mk, dx in S: ax.plot([p + dx for p in d], [v[1] for v in d.values()], mk, color=col, ms=3.7, mew=0, label=lab, zorder=3)
found = [p for p in range(1, 33) if S[0][1][p][0]]; assert all([p for p in range(1, 33) if d[p][0]] == found for _, d, *_ in S)
ax.set_xticks(range(1, 33)); ax.set_xticklabels(range(1, 33), fontsize=7)
for t, p in zip(ax.get_xticklabels(), range(1, 33)):
    if p in found: t.set_fontweight("bold")
ax.set_xlim(0.3, 32.7); ax.set_ylim(30, 48); ax.set_yticks((30, 34, 38, 42, 46)); ax.grid(visible=False); [ax.axhline(v, color="#e3e3e3", lw=0.6, zorder=0) for v in (38, 42, 46)]
ax.text(0.5, 34.25, "threshold", fontsize=7, color="#555555", va="bottom"); ax.set_xlabel("PRN (detected ones in bold)"); ax.set_ylabel("Estimated $C/N_0$ (dB-Hz)")
ax.legend(loc="upper left", fontsize=7, ncol=3, handletextpad=0.2, columnspacing=1.4, borderaxespad=0.1); fig.tight_layout(); fig.savefig(os.path.join(out, "rec.pdf"))
print("detected:", found, "| highest undetected reading:", {l: max(v[1] for v in d.values() if not v[0]) for l, d, *_ in S})

# ---------------------------------------------------------------- mc_chip.pdf
N, PFA = 8000, 1e-3
def load(f):
    rows = []
    for r in csv.DictReader(open(os.path.join(res, f))):
        if r["backend"] == "hmx" and int(float(r["rms"])) != 32: continue
        pr = r["present"] == "1"; d = abs(int(r["tau"]) - float(r["true_tau"])) % N
        ok = pr and abs(int(r["bin"]) - (float(r["true_hz"]) + 5000) / 500) <= 1 and min(d, N - d) <= N / 1023 / 2
        rows.append((float(r["cn0"]), int(r["trial"]), int(r["prn"]) - 1, r["backend"], pr, float(r["stat"]), ok))
    lv = sorted({r[0] for r in rows}); sh = (len(lv), 1 + max(r[1] for r in rows), 32)
    A = {e: (np.zeros(sh), np.zeros(sh, bool)) for e in ("fft", "hmx")}; P = np.zeros(sh, bool)
    for c, t, p, e, pr, st, ok in rows: i = lv.index(c); A[e][0][i, t, p] = st; A[e][1][i, t, p] = ok; P[i, t, p] = pr
    return np.array(lv), A, P
def pds(A, P, idx):
    o, tk = {}, lambda a: np.take_along_axis(a, idx[:, :, None], axis=1); p = tk(P)
    for e, (s, c) in A.items(): s = tk(s); o[e] = ((s > np.quantile(s[~p], 1 - PFA, method="higher")) & tk(c) & p).sum((1, 2)) / p.sum((1, 2))
    return o
D = {}; C = {}
for eng, f in (("Hexagon", "qcs8550/mc/roc_K%d.csv"), ("Hailo-8", "rpi5/mc/roc_K%d_hailo.csv")):
    rng = np.random.default_rng(1)
    for K in (1, 5, 20):
        lv, A, P = load(f % K); nl, nt = P.shape[:2]; o = pds(A, P, np.tile(np.arange(nt), (nl, 1))); C[eng, K] = (lv, o); B = []
        for _ in range(2000): r = pds(A, P, rng.integers(0, nt, size=(nl, nt))); B.append([cross(lv, r["hmx"], q) - cross(lv, r["fft"], q) for q in (0.5, 0.9)])
        lo, hi = np.nanpercentile(np.array(B), [2.5, 97.5], axis=0)
        for i, q in enumerate((0.5, 0.9)):
            D[eng, K, q] = (cross(lv, o["hmx"], q) - cross(lv, o["fft"], q), lo[i], hi[i])
            print("%-8s K=%2d Pd=%.1f  FFT %.2f  circulant %.2f  difference %+.2f [%+.2f, %+.2f]" % (eng, K, q, cross(lv, o["fft"], q), cross(lv, o["hmx"], q), *D[eng, K, q]))
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": (1.2, 1)})
for K, xt in ((1, 47.0), (5, 40.8), (20, 35.8)):
    lv, o = C["Hexagon", K]; first = K == 1
    a.plot(lv, o["fft"], "-", color=POCK, lw=1.3, label="FFT, single precision" if first else None)
    a.plot(lv, o["hmx"], "o", color=OURS, ms=4.2, mfc="none", mew=1.0, label="circulant, Hexagon" if first else None)
    lv, o = C["Hailo-8", K]; a.plot(lv, o["hmx"], "s", color=OURS2, ms=2.2, mew=0, label="circulant, Hailo-8" if first else None)
    a.text(xt, 1.045, "$K$ = %d" % K, fontsize=7, va="bottom", ha="center")
a.set_xlabel("True $C/N_0$ (dB-Hz)"); a.set_ylabel("Detection probability $P_d$"); a.set_ylim(-0.03, 1.14); a.set_yticks((0, 0.2, 0.4, 0.6, 0.8, 1)); a.set_xlim(25.5, 50.5)
a.axhline(0.9, color="#999999", lw=0.8, ls=":")
a.set_title("(a) Detection", fontsize=8.5, loc="left")
for ax, q, tag in ((b, 0.9, "(b) "),):                      # linear time axis: K at its true distance
    ax.axhline(0, color="#777777", lw=0.9, zorder=1)
    for eng, col, mk, dx in (("Hexagon", OURS, "o", -0.35), ("Hailo-8", OURS2, "s", 0.35)):
        for K in (1, 5, 20):
            m, lo, hi = D[eng, K, q]
            ax.plot((K + dx, K + dx), (lo, hi), "-", color=col, lw=1.3, zorder=2); ax.plot(K + dx, m, mk, color=col, ms=4.4, mew=0, zorder=3)
        m, lo, hi = D[eng, 20, q]; t = ("%+.2f" % m).replace("-", "\u2212")            # values at K = 20: Hexagon below its interval, Hailo-8 beside its point
        ax.text(*((20 + dx, lo - 0.015) if dx < 0 else (20 + 2.6 * dx, m)), t, fontsize=6.8, va="top" if dx < 0 else "center", ha="center" if dx < 0 else "left", color=INK)
    ax.set_xlim(0, 24.5); ax.set_xticks(range(0, 21, 5)); ax.set_ylim(-0.42, 0.42); ax.set_yticks((-0.4, -0.2, 0, 0.2, 0.4))
    ax.set_xlabel("Integration time $K$ (ms)"); ax.set_title(tag + "Difference at $P_d$ = %.1f" % q, fontsize=8.5, loc="left")
b.set_ylabel("$C/N_0$ needed minus FFT (dB)")
b.text(10.5, 0.36, "worse than FFT", fontsize=6.6, color="#555555", ha="center"); b.text(10.5, -0.39, "better than FFT", fontsize=6.6, color="#555555", ha="center")
h, l = a.get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, fontsize=7, handlelength=1.6, columnspacing=1.8, borderaxespad=0.2)
fig.tight_layout(w_pad=0.9, rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(out, "mc_chip.pdf"))
