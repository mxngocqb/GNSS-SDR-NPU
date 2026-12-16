#!/bin/bash
# Effect of the non-coherent time K = 1, 2, 5, 10, 20 ms on the Raspberry Pi 5 (Table "integration time"),
# protocol segment at 10 s:
#   Pocket SDR on the CPU and the four-step DFT on the Hailo-8 (acq_bench.sh with -tacq K, batch 16, 3 trials)
#                                                             -> results/hailo/outp/dwell_pi.log
#   chip-rate search with the network compiled for K dwells (m93P32_K<K>.hef; K = 20: m93P32.hef), 5 trials,
#   cold and warm (10 repeats), and the detected PRNs           -> results/hailo/outp/dwell_pi_circ.log
. "$(dirname "$0")/../env.sh"
cd $PSDR/test/eval; H=$PSDR/lib/linux/hailo8
export SIGS="-sig L1CA -prn 1-32 -rfch 1" BENCH=../utest/bench_sdr_acq_fftw
for K in 1 2 5 10 20; do for t in 1 2 3; do
  echo "== K=$K trial $t"
  BENCH_OPTS="-wisdom fftw_wisdom.txt -tacq $K" OUT=$OUT/dwell/k${K}_t$t ./acq_bench.sh $REC cpu "hailo:hef=$H,batch=16" 2>&1 | grep L1CA
done; done | tee $OUT/dwell_pi.log
cd $HEF
for K in 1 2 5 10 20; do
  h=m93P32_K$K.hef; [ $K = 20 ] && h=m93P32.hef
  for t in 1 2 3 4 5; do
    c=$($BIN/chip8_run $h $DATA/dec8_t10.bin 1 /tmp/k$K.txt 4 1 2>&1 | tail -1)
    w=$($BIN/chip8_run $h $DATA/dec8_t10.bin 1 /tmp/w.txt 4 10 2>&1 | tail -1)
    echo "K=$K t=$t cold: $c | warm: $w"
  done
  echo "K=$K detected: $(awk '$3 == 1 {printf "%s ", $2}' /tmp/k$K.txt)"
done | tee $OUT/dwell_pi_circ.log
