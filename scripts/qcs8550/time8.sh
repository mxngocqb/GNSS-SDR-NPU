#!/bin/bash
# Search time under the PocketSDR-NPU benchmark protocol (Table "search time", Fig. "time per signal"):
# acq_bench.sh of PocketSDR-NPU, L1 C/A PRNs 1-32 at 8 MHz, recording at 10 s, 5 trials, no process pinning.
#   cpu   Pocket SDR on the CPU (bench_sdr_acq_fftw, FFTW wisdom of wisdom_add.c)
#   qnn   four-step DFT on the Hexagon NPU (QNN port, 4 windows per inference, int8 + fp16 tail, 3 host threads)
#   chip  chip-rate circulant search on HMX (the same segment, decimated by dec_dump; chip8_hmx, 10 repeats)
# -> $OUT/time8/t<n>/acq_{cpu,qnn}.{txt,log}, acq_chip.txt; summary lines on stdout (results/outchip8/time8.log)
. "$(dirname "$0")/../env.sh"
cd "$PSDR/test/eval"
export SIGS="-sig L1CA -prn 1-32 -rfch 1" BENCH=../utest/bench_sdr_acq_fftw BENCH_OPTS="-wisdom fftw_wisdom.txt"
for t in 1 2 3 4 5; do
  echo "=== trial $t"; O=$OUT/time8/t$t; mkdir -p $O
  OUT=$O ./acq_bench.sh $REC cpu 2>&1 | grep L1CA
  (qnn_env; OUT=$O ./acq_bench.sh $REC "qnn:model=$QNN/bin/acq_M16000_K21_w4_c3.h8.bin,threads=3" 2>&1 | grep L1CA)
  (hmx_env; $BIN/chip8_hmx $DATA/dec8_t10.bin 1 $O/acq_chip.txt 10 2>&1 | grep PRNs)
done
