#!/bin/bash
# Cost of a FastRPC call against the buffer size (Fig. callcost, "E" lines), with the 4.096-MHz chip-rate kernel
# (bin/c21) on the 29 segments of the 4.096-MHz common samples (c4_0dB.sc16, src/tools/prep_if.c).
# -> results/outchip/rpc_bench_c21.txt
. "$(dirname "$0")/../env.sh"
mkdir -p $OUT/callcost
ADSP_LIBRARY_PATH="$BIN/c21;/usr/lib/rfsa/adsp" $BIN/c21/rpc_bench $DATA/c4_0dB.sc16 29 250 | tee $OUT/callcost/rpc_bench_c21.txt
