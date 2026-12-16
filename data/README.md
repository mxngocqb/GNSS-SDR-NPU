# Data

* `design/dec8_29.bin` - 29 segments (0.25 s apart, from the start of the public recording
  `L1L2L5E5b_24MHz_20261009_0635_300s.bin` of PocketSDR-NPU) after Pocket SDR's decimation to 8 MHz, as written by
  `dec_dump` (`DEC_DUMP=dec8_29.bin dec_dump -fmt RAW16 -f 24 -fo 1568,1227.6,1176.45,1207.14 -dec 1:3:7.42
  -sig L1CA -prn 1 -rfch 1 -toff 0 -nseg 29 -tseg 0.25 <first12s.bin>`). Used by all design measurements.
* `design/dec8_t10.bin` - the segment at 10 s of the benchmark protocol (same command with `-toff 10`).
* `design/MD5SUMS` - checksums; `scripts/get_data.sh` regenerates both files on a board and checks them.
* `sens_truth/s<C/N0>.bin.txt`, `s_noise.bin.txt` - truth files (code delay, Doppler per signal and segment)
  written by `gen_sens.py` of PocketSDR-NPU with its fixed seeds; `get_data.sh` regenerates the 17 data files
  (100 segments, 250 MB each) and checks that their truth files are identical.

The recording itself (14.4 GB) is not copied here: `get_data.sh` downloads its first 576,000,000 bytes (12 s), all
that the benchmark reads, from https://www.taroz.net/ifdata/ and checks md5 `ecc38f2e6c7707e2d04a89c90ac9ae1d`.
