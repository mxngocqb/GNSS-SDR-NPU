#!/bin/bash
# Sensitivity test of PocketSDR-NPU (bench options of sens_test.sh, L1 C/A only) on the gen_sens.py data
# (Fig. and Table "sensitivity"): Pocket SDR on the CPU, the four-step DFT on the NPU, and the chip-rate HMX search
# on the same decimated samples (dec_dump + chip8_hmx, PRN 1 lines).
# -> $OUT/sens8/{cpu,qnn,chip}/res_<cn0>.txt (results/outchip8/sens8), summary by sens_sum.py
. "$(dirname "$0")/../env.sh"
U=$PSDR/test/utest; O=$OUT/sens8; mkdir -p $O/cpu $O/qnn $O/chip
C="-fmt RAW16 -f 24 -fo 1568,1227.6,1176.45,1207.14 -toff 0 -tseg 0.05 -dec 1:3:7.42"
W="-wisdom $PSDR/test/eval/fftw_wisdom.txt"
cd $U
for f in $SENS/s*.bin; do
    c=$(basename $f .bin); c=${c#s}; c=${c#_}
    SDR_ACC_PATH=$PSDR/lib/linux ./bench_sdr_acq_fftw $C $W -acc cpu -nseg 100 -sig L1CA -prn 1 -rfch 1 -o $O/cpu/res_$c.txt $f > /dev/null 2>&1
    (qnn_env; ./bench_sdr_acq_fftw $C $W -acc "qnn:model=$QNN/bin/acq_M16000_K21_w4_c3.h8.bin,threads=3" -nseg 100 -sig L1CA -prn 1 -rfch 1 \
        -o $O/qnn/res_$c.txt $f > /dev/null 2>&1)
    rm -f /tmp/dd_$c.bin; DEC_DUMP=/tmp/dd_$c.bin ./dec_dump $C -nseg 100 -sig L1CA -prn 1 -rfch 1 $f > /dev/null 2>&1
    (hmx_env; $BIN/chip8_hmx /tmp/dd_$c.bin 100 /tmp/h8_$c.txt 1 > /dev/null 2>&1)
    awk '$2 == 1' /tmp/h8_$c.txt > $O/chip/res_$c.txt; rm -f /tmp/dd_$c.bin /tmp/h8_$c.txt
    echo "$c cpu $(awk '$3 == 1' $O/cpu/res_$c.txt | wc -l) qnn $(awk '$3 == 1' $O/qnn/res_$c.txt | wc -l) chip $(awk '$3 == 1' $O/chip/res_$c.txt | wc -l) (of $(wc -l < $O/chip/res_$c.txt))"
done | tee $O/log.txt
python3 $PSDR/test/eval/sens_sum.py $SENS $O/cpu $O/qnn $O/chip > $O/sum.txt 2>&1; cat $O/sum.txt
