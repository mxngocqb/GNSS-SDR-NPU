#!/usr/bin/env bash
# Installs and builds everything the Hailo-8 experiments need on the Raspberry Pi 5 (run on the build machine).
#
# Board layout ($PI_ROOT):
#   PocketSDR-NPU/     Pocket SDR CPU search and Hailo plugin (bench_sdr_acq_fftw, released Hailo-8 HEFs), dec_dump
#   bin/               chip8_run (chip-rate search), mc_hailo (Monte Carlo), hef_load, io_lat
#   hef/               chip-rate networks (prebuilt/hailo8 or build/hailo)
#   data/              recording (first 12 s), design segments, sensitivity data (data/sens)
#   scripts/, env.sh   experiment scripts and the paths they use
#   out/               results
# Board packages: build-essential, libfftw3-dev, python3, python3-numpy, hailo-all (HailoRT 4.23 and the PCIe driver).
# On Linux 6.18 the Hailo PCIe driver prints a warning at every buffer mapping, which slows every frame:
# patch it with scripts/rpi5/hailo_pci_find_vma.patch.sh (as root, on the board). Set the CPU governor to performance.
source "$(dirname "$0")/lib.sh"
P=$(bash "$REPO/scripts/fetch_pocketsdr_npu.sh")
S="$(mktemp -d)"; trap 'rm -rf "$S"' EXIT
T="$S/stage"; mkdir -p "$T/bin" "$T/hef" "$T/data" "$T/scripts" "$T/src"
cp -r "$P" "$T/PocketSDR-NPU"
mkdir -p "$T/PocketSDR-NPU/lib/linux/hailo8"
curl -fL -o "$S/m.zip" "https://github.com/taroz/PocketSDR-NPU/releases/download/$PSDR_NPU_REF/pocketsdr-npu-models-hailo8.zip"
(cd "$T/PocketSDR-NPU/lib/linux" && unzip -q "$S/m.zip")
cp -r "$REPO/src/hailo" "$T/src/"
if ls "$BUILD"/hailo/m93P*.hef > /dev/null 2>&1; then cp "$BUILD"/hailo/m93P*.hef "$T/hef/"; else cp "$REPO"/prebuilt/hailo8/*.hef "$T/hef/"; fi
cp "$REPO"/data/design/*.bin "$T/data/"
cp "$REPO"/scripts/rpi5/*.sh "$T/scripts/"
cat > "$T/env.sh" <<EOF
# paths of the experiment scripts on the Raspberry Pi 5
ROOT=$PI_ROOT
PSDR=\$ROOT/PocketSDR-NPU; DATA=\$ROOT/data; SENS=\$ROOT/data/sens; BIN=\$ROOT/bin; HEF=\$ROOT/hef; OUT=\$ROOT/out
REC=\$DATA/L1L2L5E5b_24MHz_20261009_0635_first12s.bin
EOF
tar czf - -C "$T" . | pi "mkdir -p '$PI_ROOT' && tar xzf - -C '$PI_ROOT'"
pi bash -s <<EOF
set -e; cd '$PI_ROOT'
(cd PocketSDR-NPU/lib/build && make USE_FFTW=1 USE_HAILO=1 > /dev/null && make USE_FFTW=1 USE_HAILO=1 install > /dev/null)
(cd PocketSDR-NPU/test/utest && make bench_sdr_acq_fftw dec_dump > /dev/null)
(cd PocketSDR-NPU/test/eval && gcc -O2 -o wisdom_add wisdom_add.c -lfftw3f && ./wisdom_add fftw_wisdom.txt 16000 48000 64000 160000 320000)
for p in chip8_run mc_hailo hef_load io_lat; do
    g++ -O3 -std=c++17 -mcpu=native src/hailo/\$p.cpp -lhailort -lpthread -o bin/\$p
done
chmod +x scripts/*.sh; ls -l bin hef PocketSDR-NPU/test/utest/bench_sdr_acq_fftw PocketSDR-NPU/test/utest/dec_dump
EOF
echo "Raspberry Pi 5 ready. Next: scripts/get_data.sh pi, then the experiments in $PI_ROOT/scripts (see README)."
