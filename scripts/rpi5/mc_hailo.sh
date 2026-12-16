#!/bin/bash
# Monte Carlo on the Hailo-8 (Sect. "Monte Carlo"): the chip-rate networks for K = 1, 5, 20 dwells search the
# int16 signals that gnss_hmx_eval roc wrote on the QCS8550 (scripts/qcs8550/mc.sh with DUMP=1; copy mc<K>.i16 to
# $DATA/mc/). The Hailo-8 statistics replace the HMX columns of roc_K<K>.csv (analysis/mc_chip8.py --hailo).
# -> $OUT/mc/mc<K>_hailo.csv (results/hailo/outp/mc)
. "$(dirname "$0")/../env.sh"
mkdir -p $OUT/mc; cd $HEF
$BIN/mc_hailo m93P32_K1.hef $DATA/mc/mc1.i16 1 34 50 100 $OUT/mc/mc1_hailo.csv
$BIN/mc_hailo m93P32_K5.hef $DATA/mc/mc5.i16 5 30 44 100 $OUT/mc/mc5_hailo.csv
$BIN/mc_hailo m93P32.hef $DATA/mc/mc20.i16 20 26 40 100 $OUT/mc/mc20_hailo.csv
