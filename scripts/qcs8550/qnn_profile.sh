#!/bin/bash
# Stage profile of the four-step DFT on the Hexagon NPU (Table "runtime breakdown"), segment at 10 s:
# SDR_ACC_QNN_PROF=1 prints the time per call of input preparation, graph execution and output.
# -> results/outchip8/design/qnn8_profile.txt
. "$(dirname "$0")/../env.sh"
cd "$PSDR/test/eval"; mkdir -p $OUT/qnn_profile
qnn_env; export SDR_ACC_QNN_PROF=1 SIGS="-sig L1CA -prn 1-32 -rfch 1" BENCH=../utest/bench_sdr_acq_fftw BENCH_OPTS="-wisdom fftw_wisdom.txt"
OUT=$OUT/qnn_profile ./acq_bench.sh $REC "qnn:model=$QNN/bin/acq_M16000_K21_w4_c3.h8.bin,threads=3"
grep -h "L1CA:\|acc:\|sdr_acc_qnn" $OUT/qnn_profile/acq_qnn.log
