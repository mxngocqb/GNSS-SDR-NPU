#!/bin/bash
# Chip-rate circulant search on the Hailo-8 (chip8_run: host prepares the chip sums of 8 phases and 21 bins, two
# 4-phase frames per search, 4 host threads):
#   1) protocol segment at 10 s, 5 trials: first search after set-up (cold) and mean of 10 repeats (warm)
#      (Table "search time")                                  -> results/hailo/outp/prep2/timing.txt, t10_*.txt
#   2) 29 design segments, networks of 8, 16 and 32 PRNs (Fig. fill, Table "batching", public recording)
#                                                             -> results/hailo/outp/prep2/design.txt, d_*.txt
. "$(dirname "$0")/../env.sh"
R=$OUT/chip8; mkdir -p $R; cd $HEF
for t in 1 2 3 4 5; do
  c=$($BIN/chip8_run m93P32.hef $DATA/dec8_t10.bin 1 $R/t10_$t.txt 4 1 2>&1 | tail -1)
  w=$($BIN/chip8_run m93P32.hef $DATA/dec8_t10.bin 1 /tmp/w.txt 4 10 2>&1 | tail -1)
  echo "trial $t cold: $c | warm(10): $w"
done | tee $R/timing.txt
for h in m93P8 m93P16 m93P32; do
  echo "== $h"; $BIN/chip8_run $h.hef $DATA/dec8_29.bin 29 $R/d_$h.txt 4 1 2>&1 | tail -2
done | tee $R/design.txt
