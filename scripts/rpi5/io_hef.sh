#!/bin/bash
# Cost of a Hailo-8 frame against its size (Fig. callcost) with identity networks io_<H>x<W>x16.hef
# (src/hailo/probe_io.py io H W 16, compiled with the Hailo Dataflow Compiler; copy them to $HEF), and the time to
# load the chip-rate network (Sect. DP2).   -> results/hailo/outp/io_lat.txt, results/hailo/outp/hef_load/hef_load.txt
. "$(dirname "$0")/../env.sh"
mkdir -p $OUT/io; cd $HEF
for s in 8 16 32 64 128 256; do $BIN/io_lat io_${s}x${s}x16.hef; done | tee $OUT/io/io_lat.txt
for r in 1 2 3; do $BIN/hef_load m93P32.hef; done | tee $OUT/io/hef_load.txt
