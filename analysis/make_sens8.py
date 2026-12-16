#!/usr/bin/env python3
"""Sensitivity test of the PocketSDR-NPU protocol (gen_sens.py data, sens_sum.py criteria, L1 C/A, 8 MHz):
P_d against C/N0 on both platforms, three searches each (fig/sens8.pdf).
    python3 analysis/make_sens8.py results figures
Inputs: hailo/outp/sens8/sum.txt (Raspberry Pi 5 + Hailo-8) and outchip8/sens8/sum.txt (QCS8550), outputs of
sens_sum.py over the result directories cpu, hailo / qnn and chip."""
import os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "legend.frameon": False})
OURS, POCK, CPU = "#c8602a", "#3461a8", "#555555"


def read(f):
    res, cur = {}, None
    for l in open(f):
        m = re.match(r"out/(\w+) L1CA", l)
        if m: cur = m.group(1); res[cur] = []
        m = re.match(r"\s+C/N0\s+(\S+): Pd\s+(\S+)", l)
        if m and cur: res[cur].append((float(m.group(1)), float(m.group(2))))
    return res


def c50(pts):
    for (c0, p0), (c1, p1) in zip(pts, pts[1:]):
        if p0 < 0.5 <= p1: return c0 + (0.5 - p0) / (p1 - p0) * (c1 - c0)


panels = [("(a) Raspberry Pi 5 + Hailo-8", "hailo/outp/sens8/sum.txt",
           [("cpu", "Pocket SDR, CPU", CPU, "o"), ("hailo", "Four-step DFT, Hailo-8", POCK, "s"), ("chip", "Circulant, chip rate", OURS, "^")]),
          ("(b) QCS8550", "outchip8/sens8/sum.txt",
           [("cpu", "Pocket SDR, CPU", CPU, "o"), ("qnn", "Four-step DFT, Hexagon NPU", POCK, "s"), ("chip", "Circulant, chip rate (HMX)", OURS, "^")])]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, (title, f, curves) in zip(axs, panels):
    r = read(os.path.join(src, f))
    for key, lab, col, mk in curves:
        pts = [p for p in r[key] if 29.5 <= p[0] <= 40.5]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, color=col, ms=3.4, lw=1.2,
                label="%s (%.2f)" % (lab, c50(r[key])))
    ax.axhline(0.5, color=CPU, ls=":", lw=0.7)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.set_xlabel("$C/N_0$ (dB-Hz)")
    ax.legend(loc="upper left", fontsize=6.5, title="$C/N_0$ at $P_d = 0.5$", title_fontsize=6.5)
axs[0].set_ylabel("Detection probability $P_d$")
fig.tight_layout()
fig.savefig(os.path.join(out, "sens8.pdf"))
