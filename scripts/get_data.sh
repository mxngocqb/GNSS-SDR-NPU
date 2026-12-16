#!/usr/bin/env bash
# Puts the input data on a board (run on the build machine):  scripts/get_data.sh qcs|pi
#   1. The public recording of PocketSDR-NPU (Pocket SDR FE 4CH, RAW16, 24 MHz, 300 s, 14.4 GB): only its first
#      12 s (576,000,000 bytes) are read by the benchmark protocol, so only they are downloaded (HTTP range).
#   2. The 20-ms design segments and the protocol segment, decimated to 8 MHz by dec_dump (also in data/design/;
#      regenerated here and checked against data/design/MD5SUMS).
#   3. The synthetic data of the sensitivity test (gen_sens.py of PocketSDR-NPU, fixed seeds, 17 files of 250 MB)
#      and checked against the truth files in data/sens_truth/.
source "$(dirname "$0")/lib.sh"
case "${1:-}" in qcs) H="$QCS_HOST"; R="$QCS_ROOT";; pi) H="$PI_HOST"; R="$PI_ROOT";; *) echo "usage: $0 qcs|pi"; exit 1;; esac
URL=https://www.taroz.net/ifdata/L1L2L5E5b_24MHz_20261009_0635_300s.bin
F=L1L2L5E5b_24MHz_20261009_0635_first12s.bin
ssh "$H" bash -s <<EOF
set -e; cd '$R'; . ./env.sh; mkdir -p "\$SENS"
[ -f "\$REC" ] || curl -fL -r 0-575999999 -o "\$REC" '$URL'
echo "ecc38f2e6c7707e2d04a89c90ac9ae1d  \$REC" | md5sum -c
C="-fmt RAW16 -f 24 -fo 1568,1227.6,1176.45,1207.14 -dec 1:3:7.42 -sig L1CA -prn 1 -rfch 1"
cd "\$PSDR/test/utest"
rm -f /tmp/dec8_29.bin /tmp/dec8_t10.bin
DEC_DUMP=/tmp/dec8_29.bin ./dec_dump \$C -toff 0 -nseg 29 -tseg 0.25 "\$REC" > /dev/null 2>&1
DEC_DUMP=/tmp/dec8_t10.bin ./dec_dump \$C -toff 10 "\$REC" > /dev/null 2>&1
echo "b25bb94f62c688e9e0f1ca0a32c49dfc  /tmp/dec8_29.bin" | md5sum -c
echo "a177bcbb97cfa6b28ea507bd75331d70  /tmp/dec8_t10.bin" | md5sum -c
mv /tmp/dec8_29.bin /tmp/dec8_t10.bin "\$DATA/"
cd "\$PSDR/test/eval"
for c in 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45; do
    [ -f "\$SENS/s\$c.bin" ] || python3 gen_sens.py \$c 100 "\$SENS/s\$c.bin" > /dev/null
done
[ -f "\$SENS/s_noise.bin" ] || python3 gen_sens.py 0 100 "\$SENS/s_noise.bin" -noise > /dev/null
ls -l "\$DATA" "\$SENS" | head -40
EOF
# the truth files written by gen_sens.py must equal those of the article
for f in "$REPO"/data/sens_truth/*.txt; do
    ssh "$H" "cat '$R/data/sens/$(basename "$f")'" | cmp -s - "$f" && echo "ok $(basename "$f")" || echo "DIFFERS $(basename "$f")"
done
