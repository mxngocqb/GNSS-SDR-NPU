#!/bin/bash
# Configurations of the four-step DFT on the Hexagon NPU (windows per inference, precision), one trial each, same
# protocol as time8.sh; the fastest (w4_c3.h8) is the baseline of the article.
# -> $OUT/sweep_<config>/acq_qnn.{txt,log} (results/qcs8550/fourstep_sweep/sweep_*, sweep_summary.txt)
. "$(dirname "$0")/../env.sh"
cd "$PSDR/test/eval"; qnn_env
export SIGS="-sig L1CA -prn 1-32 -rfch 1" BENCH=../utest/bench_sdr_acq_fftw BENCH_OPTS="-wisdom fftw_wisdom.txt"
for m in w1_c3.fp16 w1_c3.a16 w1_c3.h8 w2_c3.fp16 w2_c3.a16 w4_c3.fp16 w4_c3.a16 w4_c3.h8 w5_c3.fp16 w10_c3.fp16 w20_c3.fp16; do
  echo "--- $m"; OUT=$OUT/sweep_$m ./acq_bench.sh $REC "qnn:model=$QNN/bin/acq_M16000_K21_$m.bin,threads=3" 2>&1 | grep L1CA
done
