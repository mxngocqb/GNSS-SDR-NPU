#!/usr/bin/env bash
# Downloads PocketSDR-NPU (T. Suzuki, BSD 2-clause; the version used in the article is tag v1.0) into
# build/PocketSDR-NPU and adds what the comparison needs:
#   - option -tacq <ms> of bench_sdr_acq (non-coherent time of the dwell sweep), src/pocketsdr/bench_sdr_acq_tacq.patch
#   - dec_dump: bench_sdr_acq that writes the decimated samples the search sees (src/pocketsdr/dec_dump.c)
#   - the QNN plugin of the four-step DFT on the Hexagon NPU (src/qnn/sdr_acc_qnn.cpp)
source "$(dirname "$0")/lib.sh"
P="$BUILD/PocketSDR-NPU"
if [ ! -d "$P" ]; then
    mkdir -p "$BUILD"
    curl -fL "https://codeload.github.com/taroz/PocketSDR-NPU/tar.gz/refs/tags/$PSDR_NPU_REF" | tar xz -C "$BUILD"
    mv "$BUILD/PocketSDR-NPU-${PSDR_NPU_REF#v}" "$P" 2>/dev/null || mv "$BUILD"/PocketSDR-NPU-* "$P"
    (cd "$P" && patch -p1 < "$REPO/src/pocketsdr/bench_sdr_acq_tacq.patch")
    cp "$REPO/src/pocketsdr/dec_dump.c" "$P/test/src/dec_dump.c"
    cp "$REPO/src/qnn/sdr_acc_qnn.cpp" "$P/src/sdr_acc_qnn.cpp"
    cat >> "$P/test/utest/makefile" <<'EOF'

# dec_dump (npu-chiprate-acquisition): bench_sdr_acq with FFTW that writes the decimated samples (DEC_DUMP=file)
dec_dump$(EXE): $(TEST_SRC)/dec_dump.c $(SRC_bench_sdr_acq) $(LIB_DIR)/librtk.a
	$(CC) $(FFTW_CFLAGS) $(LDFLAGS) -o $@ $(TEST_SRC)/dec_dump.c $(SRC_bench_sdr_acq) $(FFTW_LDLIBS)
EOF
fi
echo "$P"
