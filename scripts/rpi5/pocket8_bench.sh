#!/bin/bash
# Search time of PocketSDR-NPU on the Raspberry Pi 5 under its own benchmark protocol (Table "search time"):
# acq_bench.sh, L1 C/A PRNs 1-32 at 8 MHz, recording at 10 s, 5 trials, no process pinning:
# Pocket SDR on the CPU (FFTW) and the four-step DFT on the Hailo-8 (released HEFs, batch 1 and 16).
# -> $OUT/pocket8/t<n>/ (results/hailo/outp/pocket8_timing.txt)
. "$(dirname "$0")/../env.sh"
cd "$PSDR/test/eval"; H=$PSDR/lib/linux/hailo8
export SIGS="-sig L1CA -prn 1-32 -rfch 1" BENCH=../utest/bench_sdr_acq_fftw BENCH_OPTS="-wisdom fftw_wisdom.txt"
for t in 1 2 3 4 5; do
  OUT=$OUT/pocket8/t$t ./acq_bench.sh $REC cpu "hailo:hef=$H" "hailo:hef=$H,batch=16" 2>&1 | grep -E "===|L1CA"
done
