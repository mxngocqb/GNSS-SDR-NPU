#!/usr/bin/env python3
"""Figures of the section "Acquisition time" (L1 C/A, 8 MHz, 21 Doppler bins), read from the raw logs:
  time8.pdf  time per signal of the four searches on both boards (20 ms, 32 PRNs)
  batch.pdf  circulant search alone: time per satellite and per dwell against the size of the batch
    python3 analysis/fig_time.py results figures"""
import os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
rd = lambda *p: open(os.path.join(res, *p)).read()
mean = lambda v: sum(v) / len(v)
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "legend.frameon": False})
OURS, FOUR, POCK, CFFT, INK = "#c8602a", "#3461a8", "#555555", "#a3a3a3", "#222222"

# (mean, min, max) ms per signal over five runs: qcs8550/time8/time8.log, rpi5/pocket8_timing.txt, rpi5/prep2/timing.txt
T = {"QCS8550": {"pock": (25.48, 24.14, 26.46), "four": (18.86, 18.63, 19.16), "ours": (1.672, 1.64, 1.72)},
     "Pi": {"pock": (51.97, 51.73, 52.25), "four": (23.29, 23.17, 23.40), "ours": (3.94, 3.94, 3.95)}}
# C/A-tuned FFT search on the CPU: median over the 29 design segments, fastest thread count of each board
f = re.findall(r"32 PRNs x 21 bins x 20 ms, (\d) threads: median ([\d.]+) ms", rd("qcs8550/design/fft8_cpu.txt"))
f = [(int(a), float(b)) for a, b in f]                     # first two lines QCS8550, last two Raspberry Pi 5
cfft = {"QCS8550": min(b for a, b in f[:2]) / 32, "Pi": min(b for a, b in f[2:]) / 32}
print("C/A-tuned FFT per signal:", {k: round(v, 2) for k, v in cfft.items()})
NAME = {"QCS8550": "QCS8550, Hexagon NPU", "Pi": "Raspberry Pi 5 + Hailo-8"}

# ---------------------------------------------------------------- time8.pdf
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.15), sharex=True, sharey=True)
for ax, (b, tag) in zip(axs, (("QCS8550", "(a) "), ("Pi", "(b) "))):
    rows = [("Pocket SDR, CPU", T[b]["pock"], POCK), ("Four-step DFT, NPU", T[b]["four"], FOUR),
            ("FFT, C/A-tuned, CPU", (cfft[b],) * 3, CFFT), ("Circulant, chip rate, NPU", T[b]["ours"], OURS)]
    o = {"QCS8550": 53.5, "Pi": 126.0}[b] / 32
    for y, (lab, (m, lo, hi), col) in zip((3, 2, 1, 0), rows):
        ax.barh(y, m, height=0.58, color=col, edgecolor="none")
        if hi > lo: ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        ax.text(hi + 1.4, y, "%.2f ms" % m, va="center", fontsize=7.3, color=INK, fontweight="bold" if y == 0 else "normal")
        ax.text(92, y, "%.1f×" % (m / o) if y else "", va="center", ha="right", fontsize=7.8, color=INK, fontweight="bold")
        print("  %-8s %-26s %6.2f ms  circulant faster by %.1f" % (b, lab, m, m / o))
    ax.text(92, 3.62, "circulant faster by", va="bottom", ha="right", fontsize=6.8, color="#555555")
    ax.set_yticks((3, 2, 1, 0)); ax.set_yticklabels([r[0] for r in rows], fontsize=7.5); ax.tick_params(axis="y", length=0)
    ax.set_title(tag + NAME[b], fontsize=8.5, loc="left", pad=11)
    ax.grid(axis="y", visible=False); ax.set_axisbelow(True); ax.set_xlim(0, 92); ax.set_ylim(-0.5, 3.6); ax.set_xticks((0, 20, 40, 60))
    ax.set_xlabel("Search time per signal (ms)")
fig.tight_layout(w_pad=1.6); fig.savefig(os.path.join(out, "time8.pdf"))

# ---------------------------------------------------------------- batch.pdf
# the circulant search alone: cost of one satellite and of one dwell against the size of the batch
C8, F8 = {}, {}
for l in rd("qcs8550/design/hmx8.txt").split("\n"):          # medians over the 29 design segments; the last block is the final kernel
    q = l.split()
    if q and q[0] == "calls": C8[int(q[1])] = float(q[2])                         # satellites, 20 dwells
    if q and q[0] == "fill" and q[2] == "32": F8[int(q[1])] = float(q[3])         # dwells, 32 satellites
HA = {int(q[1]): float(q[6]) for q in (l.split() for l in rd("qcs8550/design/hailo8.txt").split("\n")) if q and q[0].startswith("m93P")}
rep = {}                                                       # Hailo-8: mean of ten searches in each of five runs
for k, v in re.findall(r"^K=(\d+) t=\d cold:.*?\| warm:.*?total mean ([\d.]+)", rd("rpi5/dwell_pi_circ.log"), re.M): rep.setdefault(int(k), []).append(float(v))
HK = {k: mean(v) for k, v in rep.items()}
OURS2 = "#7d3cc0"                                              # Hailo-8, as in the figures of Sect. 6
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
for a, hx, ha, ticks, xl, yl, t in ((ax[0], C8, HA, range(0, 33, 8), "Satellites in the batch", "Time per satellite (ms)", "(a) Batch of satellites, 20 dwells"),
                                    (ax[1], F8, HK, range(0, 21, 5), "Dwells of 1 ms in the batch", "Time per dwell (ms)", "(b) Batch of dwells, 32 satellites")):
    for d, col, mk, lab in ((hx, OURS, "o", "QCS8550, Hexagon NPU"), (ha, OURS2, "s", "Raspberry Pi 5 + Hailo-8")):
        x = sorted(d); y = [d[k] / k for k in x]; a.plot(x, y, mk + "-", color=col, ms=4, lw=1.6, label=lab)
        up = d is hx and a is ax[1]
        a.annotate("%.1f" % y[0], (x[0], y[0]), textcoords="offset points", xytext=(6, 2), va="center", fontsize=7, color=INK)
        a.annotate("%.1f" % y[-1], (x[-1], y[-1]), textcoords="offset points", xytext=(6, 0), va="center", fontsize=7, color=INK)
        print(t, lab, ["%d: %.2f" % (k, v) for k, v in zip(x, y)])
    a.set_xticks(ticks); a.set_xlim(0, max(ticks) * 1.1); a.set_ylim(0, 16); a.set_yticks((0, 5, 10, 15)); a.set_xlabel(xl); a.set_ylabel(yl); a.tick_params(labelleft=True); a.set_title(t, fontsize=8.5, loc="left")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, fontsize=7, handlelength=1.8, columnspacing=2.2, borderaxespad=0.2)
fig.tight_layout(w_pad=1.6, rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(out, "batch.pdf"))
