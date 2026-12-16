#!/bin/bash
# Chip-rate HMX search on the 29 design segments (8 MHz, 21 bins of 500 Hz from -5 kHz), medians over segments:
#   calls   32, 16, 8, 4, 2, 1 PRNs per call, 20 ms               (Fig. fill, Table "batching satellites")
#   fill    1, 2, 5, 10, 20 ms per call, 32 and 1 PRNs            (Fig. fill)
#   abl     kernel variants: 0x80000 int32 read-out of the library, 0 final, 0x1000 without power accumulation,
#           0x3000 HMX only                                       (Table "kernel time")
#   strm    code tiles resident in VTCM (0) or kept in DDR and copied before each PRN (0x100000)   (Sect. DP2)
#   one     one 1-ms dwell, 80 bins of 250 Hz (80-bin kernel)     (Discussion, arithmetic cost)
# -> results/outchip8/design/hmx8.txt, results/outchip8/r2/strm.txt
. "$(dirname "$0")/../env.sh"
mkdir -p $OUT/design; hmx_env
for m in calls fill abl; do $BIN/chip8_bench $DATA/dec8_29.bin 29 -5000 500 $m 2>&1 | grep "^#\|^$m"; done | tee $OUT/design/hmx8.txt
$BIN/chip8_bench $DATA/dec8_29.bin 29 -5000 500 strm 5 2>&1 | grep "^#\|^strm" | tee $OUT/design/strm.txt
(export ADSP_LIBRARY_PATH="$BIN/c80;/usr/lib/rfsa/adsp"; $BIN/c80/chip8_bench $DATA/dec8_29.bin 29 -10000 250 one 2>&1 | grep "^#\|^one") \
  | tee -a $OUT/design/hmx8.txt
