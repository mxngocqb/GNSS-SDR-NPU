#!/bin/bash
# Effect of the non-coherent time K = 1, 2, 5, 10, 20 ms (Table "integration time"), protocol segment at 10 s:
# Pocket SDR on the CPU and the four-step DFT (acq_bench.sh with -tacq K, 3 trials each), and the chip-rate HMX
# search (chip8_bench fill, 10 repeats).   -> results/outchip8/dwell_qcs.log
. "$(dirname "$0")/../env.sh"
cd "$PSDR/test/eval"
export SIGS="-sig L1CA -prn 1-32 -rfch 1" BENCH=../utest/bench_sdr_acq_fftw
for K in 1 2 5 10 20; do for t in 1 2 3; do
  echo "== K=$K trial $t"
  BENCH_OPTS="-wisdom fftw_wisdom.txt -tacq $K" OUT=$OUT/dwell/k${K}_t$t ./acq_bench.sh $REC cpu 2>&1 | grep L1CA
  (qnn_env; BENCH_OPTS="-wisdom fftw_wisdom.txt -tacq $K" OUT=$OUT/dwell/k${K}_t$t ./acq_bench.sh $REC \
      "qnn:model=$QNN/bin/acq_M16000_K21_w4_c3.h8.bin,threads=3" 2>&1 | grep L1CA)
done; done
echo "== HMX fill (dec8_t10, 1 segment x 10)"
hmx_env; $BIN/chip8_bench $DATA/dec8_t10.bin 1 -5000 500 fill 10 2>&1 | grep "^#\|fill"
