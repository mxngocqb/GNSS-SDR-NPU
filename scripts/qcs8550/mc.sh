#!/bin/bash
# Monte Carlo detection test against a single-precision FFT search (Sect. "Monte Carlo"), 8 MHz, 21 bins of 500 Hz:
# gnss_hmx_eval roc <K> <trials> <cn0_lo> <cn0_hi> <cn0_step> <rms> <threads> <out.csv>, host threads on cores 3-5.
# With DUMP=1 it also writes the int16 samples of every trial (mc<K>.i16) for the Hailo-8 run (scripts/rpi5/mc_hailo.sh),
# skipping the searches (same seeds, so the same signals).
# -> $OUT/mc/roc_K{1,5,20}.csv (results/outchip8/mc), analysed by analysis/mc_chip8.py
. "$(dirname "$0")/../env.sh"
mkdir -p $OUT/mc; cd $OUT/mc; hmx_env
run() { # run K cn0_lo cn0_hi
  if [ "${DUMP:-0}" = 1 ]; then GNSS_EVAL_DUMP=mc$1.i16 GNSS_EVAL_NOREF=1 taskset -c 3-5 $BIN/gnss_hmx_eval roc $1 100 $2 $3 1 32 3 /dev/null
  else taskset -c 3-5 $BIN/gnss_hmx_eval roc $1 100 $2 $3 1 32 3 roc_K$1.csv; fi
}
run 1 34 50; run 5 30 44; run 20 26 40
