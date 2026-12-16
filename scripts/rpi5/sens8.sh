#!/bin/bash
# Sensitivity test of PocketSDR-NPU (bench options of sens_test.sh, L1 C/A only) on the gen_sens.py data
# (Fig. and Table "sensitivity"): Pocket SDR on the CPU, the four-step DFT on the Hailo-8 (released HEFs, batch 16),
# and the chip-rate search on the same decimated samples (dec_dump + chip8_run, PRN 1 lines).
# -> $OUT/sens8/{cpu,hailo,chip}/res_<cn0>.txt (results/hailo/outp/sens8, chip: results/hailo/outp/prep2/sens)
. "$(dirname "$0")/../env.sh"
U=$PSDR/test/utest; O=$OUT/sens8; mkdir -p $O/cpu $O/hailo $O/chip
export SDR_ACC_PATH=$PSDR/lib/linux
C="-fmt RAW16 -f 24 -fo 1568,1227.6,1176.45,1207.14 -toff 0 -tseg 0.05 -dec 1:3:7.42"
W="-wisdom $PSDR/test/eval/fftw_wisdom.txt"; H=$PSDR/lib/linux/hailo8
cd $U
for f in $SENS/s*.bin; do
    c=$(basename $f .bin); c=${c#s}; c=${c#_}
    ./bench_sdr_acq_fftw $C $W -acc cpu -nseg 100 -sig L1CA -prn 1 -rfch 1 -o $O/cpu/res_$c.txt $f > /dev/null 2>&1
    ./bench_sdr_acq_fftw $C $W -acc hailo:hef=$H,batch=16 -nseg 100 -sig L1CA -prn 1 -rfch 1 -o $O/hailo/res_$c.txt $f > /dev/null 2>&1
    DEC_DUMP=/tmp/dd_$c.bin ./dec_dump $C -nseg 100 -sig L1CA -prn 1 -rfch 1 $f > /dev/null 2>&1
    (cd $HEF && $BIN/chip8_run m93P32.hef /tmp/dd_$c.bin 100 /tmp/c8_$c.txt 4 1 2>/dev/null)
    awk '$2 == 1' /tmp/c8_$c.txt > $O/chip/res_$c.txt; rm -f /tmp/dd_$c.bin /tmp/c8_$c.txt
    echo "$c cpu $(awk '$3 == 1' $O/cpu/res_$c.txt | wc -l) hailo $(awk '$3 == 1' $O/hailo/res_$c.txt | wc -l) chip $(awk '$3 == 1' $O/chip/res_$c.txt | wc -l) (of 100)"
done | tee $O/log.txt
python3 $PSDR/test/eval/sens_sum.py $SENS $O/cpu $O/hailo $O/chip > $O/sum.txt 2>&1; cat $O/sum.txt
