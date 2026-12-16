#!/usr/bin/env python3
"""Acquisition time with the PocketSDR-NPU protocol (8 MHz, L1 C/A, 32 PRNs, 20 ms, 21 bins): time per signal of the
three searches on both platforms, mean of five runs with the range (fig/time8.pdf).
    python3 analysis/make_time8.py figures
Values: hailo/outp/pocket8_timing.txt, hailo/outp/chip8_timing.txt (Raspberry Pi 5 + Hailo-8) and
outchip8/time8.log (QCS8550), as in Table tab:time."""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "legend.frameon": False})
OURS, POCK, CPU = "#c8602a", "#3461a8", "#555555"
# (mean, min, max) ms per signal
data = {"Raspberry Pi 5 + Hailo-8": [("Pocket SDR, CPU", 51.97, 51.73, 52.25, CPU),
                                     ("Four-step DFT, NPU", 23.29, 23.17, 23.40, POCK),
                                     ("Circulant, chip rate (NPU)", 3.94, 3.94, 3.95, OURS)],
        "QCS8550": [("Pocket SDR, CPU", 25.48, 24.14, 26.46, CPU),
                    ("Four-step DFT, NPU", 18.86, 18.63, 19.16, POCK),
                    ("Circulant, chip rate (NPU)", 1.672, 1.64, 1.72, OURS)]}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2), sharex=True, sharey=True)
for ax, (plat, rows) in zip(axs, data.items()):
    y = list(range(len(rows)))[::-1]
    for yi, (lab, m, lo, hi, col) in zip(y, rows):
        ax.barh(yi, m, height=0.62, color=col, edgecolor="none")
        ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="none", ecolor="#222222", elinewidth=0.8, capsize=2)
        sp = rows[0][1] / m
        txt = f"{m:.2f} ms" + (f"  ({rows[0][1] / m:.1f}x vs CPU)" if lab != rows[0][0] else "")
        ax.text(hi + 2.5, yi, txt, va="center", fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax.set_title(plat, fontsize=8.5, loc="left")
    ax.grid(axis="y", visible=False); ax.set_axisbelow(True)
    ax.set_xlim(0, 82)
    ax.set_xlabel("Search time per signal (ms)")
fig.tight_layout()
fig.savefig(os.path.join(out, "time8.pdf"))
print("ok")
