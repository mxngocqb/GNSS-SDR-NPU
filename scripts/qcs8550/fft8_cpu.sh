#!/bin/bash
# FFT search on the CPU (our C/A-tuned PCPS, FFTW single precision, measured plans) on the 29 design segments:
# one 1-ms dwell with 80 bins of 250 Hz, and 20 ms with 21 bins of 500 Hz, on 1 and 3 threads.
# -> results/outchip8/design/fft8_cpu.txt
. "$(dirname "$0")/../env.sh"
mkdir -p $OUT/design; cd $OUT/design
for T in 1 3 1; do $BIN/fft8_bench $DATA/dec8_29.bin 29 1 $T; done | tee fft8_cpu.txt
for T in 1 3 1; do $BIN/fft8_bench $DATA/dec8_29.bin 29 20 $T 21 -5000 500; done | tee -a fft8_cpu.txt
