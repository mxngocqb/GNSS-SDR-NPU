#!/usr/bin/env python3
"""Figures of the new sections (8 MHz): cost of a call and filling the matrix product (fig/fill.pdf), time per call against
the number of satellites per call on both NPUs (fig/calls.pdf).
    python3 analysis/make_figs.py results figures
Inputs: outchip/rpc_bench_c21.txt (QCS8550, rpc_bench); Hailo-8 and Pocket SDR medians from hailo/outp and
outc (values below, with their log files)."""
import sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "legend.frameon": False})
OURS, OURS2, POCK, CPU = "#c8602a", "#e9a23b", "#3461a8", "#555555"

E, P, R, K = [], {}, {}, {}
for l in open(os.path.join(src, "outchip/rpc_bench_c21.txt")):
    f = l.split()
    if not f: continue
    if f[0] == "E": E.append((int(f[1]), float(f[2])))
    elif f[0] == "P": P[int(f[1])] = [float(x) for x in f[2:]]
    elif f[0] == "R": R[int(f[1])] = [float(x) for x in f[2:]]
    elif f[0] == "K": K[(int(f[1]), int(f[2]))] = [float(x) for x in f[3:]]

# ---------------------------------------------------------------- fill.pdf
H = []  # Hailo-8 identity networks: input bytes (= output bytes), single-frame call ms, streaming MB/s (hailo/outp/io_lat.txt)
for l in open(os.path.join(src, "hailo/outp/io_lat.txt")):
    f = l.split()
    if len(f) > 6 and f[0].endswith(".hef"): H.append((int(f[1]), float(f[3]), float(f[6])))
fig, axc = plt.subplots(figsize=(3.6, 2.5))
b = [e[0] for e in E]; t = [e[1] for e in E]
axc.loglog(b, t, "o-", color=OURS, ms=3.2, lw=1.3, label="QCS8550, FastRPC (buffer size)")
axc.loglog([h[0] for h in H], [h[1] for h in H], "s-", color=POCK, ms=3.0, lw=1.3, label="Hailo-8, PCIe (in = out size)")
axc.axvline(640000, color=CPU, ls=":", lw=0.8); axc.text(700000, 0.11, "20 ms at 8 MHz", fontsize=6.5, color=CPU)
axc.set_yticks([0.1, 0.3, 1, 3, 10]); axc.set_yticklabels(["0.1", "0.3", "1", "3", "10"]); axc.minorticks_off()
axc.set_xlabel("Bytes per call"); axc.set_ylabel("Wall time of an empty call (ms)")
axc.legend(loc="upper left", fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(out, "callcost.pdf"))
# 8 MHz design measurements: outchip8/design/hmx8.txt (chip8_bench on the QCS8550: "fill K n wall scan macs",
# "calls n wall act scan [cpu ...]") and outchip8/design/hailo8.txt (chip8_run on the Hailo-8)
F, C8 = {}, {}
for l in open(os.path.join(src, "outchip8/design/hmx8.txt")):
    f = l.split()
    if not f: continue
    if f[0] == "fill": F[(int(f[1]), int(f[2]))] = (float(f[3]), float(f[4]), float(f[5]))
    elif f[0] == "calls": C8[int(f[1])] = float(f[2])
HA = {}
for l in open(os.path.join(src, "outchip8/design/hailo8.txt")):
    f = l.split()
    if f and f[0].startswith("m93P"): HA[int(f[1])] = (float(f[3]), float(f[6]))   # Hailo part, total median
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5))
ax = [None] + list(ax)
ks = [1, 2, 5, 10, 20]
rate = [F[(k, 32)][2] / (F[(k, 32)][1] * 1e-3) / 1e12 for k in ks]
ax[1].plot(ks, rate, "o-", color=OURS, ms=3.2, lw=1.4, label="NPU search time")
for p, col, mk, lab in ((32, OURS2, "s", "wall, 32 PRNs/call"), (1, POCK, "^", "wall, 1 PRN/call")):
    w = [F[(k, p)][2] / (F[(k, p)][0] * 1e-3) / 1e12 for k in ks]
    ax[1].plot(ks, w, mk + "--", color=col, ms=3.0, lw=1.1, label=lab)
ax[1].set_xscale("log"); ax[1].set_xticks(ks); ax[1].set_xticklabels([str(k) for k in ks]); ax[1].set_ylim(0, 7)
ax[1].set_xlabel("ms of signal per call"); ax[1].set_ylabel("Effective rate (TMAC/s)")
ax[1].set_title("(a) Filling HMX (QCS8550)", fontsize=8.5, loc="left"); ax[1].legend(loc="upper left", fontsize=6.5)
# Hailo-8: chip-rate networks of 8/16/32 PRNs, 7.03e9 MACs per PRN over 20 ms at 8 MHz (two frames of four phases);
# four-step DFT: 1.161e10 MACs per PRN (60 inferences of 1.935e8) in 23.29 ms per signal
MPRN, M4 = 6720 * 1023 * 1023, 60 * 1.935e8
np_ = [8, 16, 32]
ax[2].plot(np_, [n * MPRN / (HA[n][0] * 1e-3) / 1e12 for n in np_], "o-", color=OURS, ms=3.2, lw=1.4, label="circulant, chip rate")
ax[2].plot([1], [M4 / 23.29e-3 / 1e12], "^", color=POCK, ms=4, label="four-step DFT (per PRN)")
ax[2].set_xscale("log", base=2); ax[2].set_xticks([1, 2, 4, 8, 16, 32]); ax[2].set_xticklabels(["1", "2", "4", "8", "16", "32"])
ax[2].set_ylim(0, 2.2); ax[2].set_xlabel("PRNs in one network and call"); ax[2].set_ylabel("Effective rate (TMAC/s)")
ax[2].set_title("(b) Filling the Hailo-8", fontsize=8.5, loc="left"); ax[2].legend(loc="upper left", fontsize=6.5)
fig.tight_layout()
fig.savefig(os.path.join(out, "fill.pdf"))

# ---------------------------------------------------------------- calls.pdf
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
n = [1, 2, 4, 8, 16, 32]
# per-signal times of Table tab:time (8 MHz protocol): QCS8550 CPU 25.48, four-step NPU 18.86; Pi CPU 51.97, Hailo 23.29
ax[0].plot(n, [C8[k] for k in n], "o-", color=OURS, ms=3.5, lw=1.4, label="circulant, chip rate (HMX)")
ax[0].plot(n, [18.86 * k for k in n], "^-", color=POCK, ms=3, lw=1.1, label="four-step DFT, NPU (1 call per PRN)")
ax[0].plot(n, [25.48 * k for k in n], "v-", color=CPU, ms=3, lw=1.1, label="Pocket SDR, CPU")
ax[0].set_title("(a) QCS8550, Hexagon NPU", fontsize=8.5, loc="left")
ax[1].plot(np_, [HA[k][1] for k in np_], "o-", color=OURS, ms=3.5, lw=1.4, label="circulant, chip rate (one network)")
ax[1].plot(n, [23.29 * k for k in n], "^-", color=POCK, ms=3, lw=1.1, label="four-step DFT, Hailo-8 (batch 16)")
ax[1].plot(n, [51.97 * k for k in n], "v-", color=CPU, ms=3, lw=1.1, label="Pocket SDR, CPU")
ax[1].set_title("(b) Raspberry Pi 5 + Hailo-8", fontsize=8.5, loc="left")
for a in ax:
    a.set_xscale("log", base=2); a.set_yscale("log")
    a.set_xticks(n); a.set_xticklabels([str(k) for k in n])
    a.set_xlabel("Satellites (PRNs) searched in one call")
    a.legend(loc="upper left", fontsize=7)
ax[0].set_ylabel("Wall time of the search (ms)\n20 ms, 21 bins, 8 MHz")
ax[0].set_ylim(5, 4000)
fig.tight_layout()
fig.savefig(os.path.join(out, "calls.pdf"))
print("ok")
