#!/usr/bin/env python3
"""Puts the Hailo-8 statistics of mc_hailo (mc<K>_hailo.csv) in place of the HMX rows (activation RMS 32) of the
Monte Carlo file of the QCS8550 (roc_K<K>.csv), so that mc_chip8.py --hailo compares the Hailo-8 with the same
FFT search on the same signals.
    mc_merge_hailo.py <roc_K.csv> <mc_K_hailo.csv> <out roc_K_hailo.csv>"""
import csv, sys
roc, hai, out = sys.argv[1:4]
H = {(float(r["cn0"]), int(r["trial"]), int(r["prn"])): r for r in csv.DictReader(open(hai))}
w = None; n = 0
with open(out, "w", newline="") as fo:
    for r in csv.DictReader(open(roc)):
        if w is None: w = csv.DictWriter(fo, r.keys()); w.writeheader()
        if r["backend"] == "hmx":
            if int(float(r["rms"])) != 32: continue
            h = H[(float(r["cn0"]), int(r["trial"]), int(r["prn"]))]; r["stat"], r["bin"], r["tau"] = h["stat"], h["bin"], h["tau"]; n += 1
        w.writerow(r)
print(out, "hailo rows", n)
