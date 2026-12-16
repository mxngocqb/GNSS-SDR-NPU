# Chip-rate circulant GPS L1 C/A acquisition on NPUs

Source code, input data, compiled networks and raw results for the article
*NPU-Accelerated GPS L1 C/A Acquisition via Chip-Rate Circulant Matrix Multiplication* (under review).

The search of a 20-ms GPS L1 C/A segment is cast as a product with the 1023 x 1023 circulant matrix of each PRN code
at the chip rate (eight sub-chip phases, 21 Doppler bins of 500 Hz, int8 activations) and runs on two NPUs:

| Platform | NPU | Chip-rate engine | Baseline compared |
| --- | --- | --- | --- |
| Qualcomm QCS8550 (Ubuntu 22.04) | Hexagon v73 HMX | `libgnss_hmx_skel.so` (FastRPC, 32 x 32 HMX tiles) | Pocket SDR on the CPU (FFTW); four-step DFT of PocketSDR-NPU ported to QNN |
| Raspberry Pi 5 + AI HAT+ (Debian 13) | Hailo-8 (PCIe Gen3 x1) | `m93P32.hef` (codes as 4-bit weights, a8_w4) | Pocket SDR on the CPU (FFTW); PocketSDR-NPU Hailo-8 plugin (released HEFs) |

All timing, sensitivity and recording tests use the benchmark protocol and the public recording of
[PocketSDR-NPU](https://github.com/taroz/PocketSDR-NPU) v1.0, so every number can be put next to theirs.

## Repository layout

```
src/
  hexagon/hmx/            cDSP kernel (gnss_chip_dsp.c), FastRPC interface (gnss_hmx.idl)
  hexagon/hmx/host/       host programs on the QCS8550: chip8_hmx (search + C/N0 per PRN), chip8_bench (design
                          measurements), gnss_hmx_eval (Monte Carlo against an FFT search), rpc_bench (call cost)
  hexagon/common/         shared PCPS code (FFT reference search of gnss_hmx_eval)
  hailo/                  circ_chip.py (ONNX network + Hailo compilation), chip8_run (search on the Hailo-8),
                          mc_hailo, hef_load, io_lat, probe_io.py (identity networks for io_lat)
  qnn/                    four-step DFT baseline on the Hexagon NPU: model generator, QNN conversion, Pocket SDR plugin
  cpu/                    fft8_bench: our C/A-tuned FFT search on the CPU (FFTW)
  pocketsdr/              dec_dump.c (bench_sdr_acq + dump of the decimated samples), -tacq patch of bench_sdr_acq.c
  tools/                  prep_if.c (4.096-MHz samples of the recording, Hailo calibration input)
scripts/
  build/                  build on the x86-64 Linux machine (Hexagon library, QNN models, Hailo HEFs)
  setup_qcs8550.sh        stage and build everything on the QCS8550
  setup_rpi5.sh           stage and build everything on the Raspberry Pi 5
  get_data.sh             download the recording, regenerate segments and sensitivity data on a board
  qcs8550/, rpi5/         one script per experiment (run on the board)
analysis/                 tables and figures from results/
prebuilt/                 the compiled HEFs and Hexagon library of the article (MD5SUMS)
data/                     20-ms design segments (8 MHz), truth files of the sensitivity data
results/                  raw logs of every experiment of the article
config.example.sh         -> copy to config.sh: SDK paths, board hosts
```

## Requirements

Build machine (x86-64 Linux, Ubuntu 22.04 tested):

* Hexagon SDK 6.4 with Hexagon Tools 19.0.04 and the Hexagon Kernel Library (HexKL) add-on (Qualcomm, free account).
* Qualcomm AI Engine Direct (QNN) SDK 2.36: only for the four-step DFT baseline on the Hexagon NPU.
* Hailo Dataflow Compiler 3.34 (Hailo developer zone): only to recompile the Hailo-8 networks; the compiled
  networks of the article are in `prebuilt/hailo8/`.
* `curl`, `ssh`, `tar`, `unzip`, Python 3 with NumPy, SciPy and Matplotlib for `analysis/`.

QCS8550 board: Ubuntu 22.04 with the FastRPC user library (`/usr/lib/libcdsprpc.so`), `gcc`, `g++`, `libfftw3-dev`,
`python3-numpy`, ssh access as root (FastRPC to the unsigned cDSP).

Raspberry Pi 5: Debian 13 / Raspberry Pi OS, AI HAT+ (Hailo-8), `hailo-all` (HailoRT 4.23 and PCIe driver),
`build-essential`, `libfftw3-dev`, `python3-numpy`, `unzip`. The Hailo PCIe driver of kernel 6.18 prints a warning
at every buffer mapping, which slows every frame: patch it with `scripts/rpi5/hailo_pci_find_vma.patch.sh` (on the
board, as root) and set the CPU governor to `performance`.

The SDKs are proprietary and not redistributed here. PocketSDR-NPU is downloaded at its v1.0 tag by the setup
scripts.

## Quick start

```bash
cp config.example.sh config.sh                   # edit SDK paths, QCS_HOST/QCS_ROOT, PI_HOST/PI_ROOT
ssh-copy-id <qcs host>; ssh-copy-id <pi host>     # the scripts use ssh keys

# 1. build on the x86-64 machine (each step is optional: prebuilt/ is used when build/ is empty)
scripts/build/build_hexagon.sh                   # -> build/hexagon/*/libgnss_hmx_skel.so
scripts/build/build_qnn_models.sh                # -> build/qnn/*.bin (four-step DFT baseline)
REC=<c4_0dB.sc16> scripts/build/build_hailo_hefs.sh   # -> build/hailo/m93P*.hef (see Notes)

# 2. stage and build on the boards
scripts/setup_qcs8550.sh
scripts/setup_rpi5.sh

# 3. input data on each board (12 s of the recording, 576 MB; sensitivity data, 17 x 250 MB)
scripts/get_data.sh qcs
scripts/get_data.sh pi

# 4. experiments: ssh to a board and run $ROOT/scripts/<name>.sh, then copy $ROOT/out back
ssh <qcs host> $QCS_ROOT/scripts/time8.sh
```

`get_data.sh` checks the md5 of every input: the first 576,000,000 bytes of
`L1L2L5E5b_24MHz_20261009_0635_300s.bin` (`ecc38f2e6c7707e2d04a89c90ac9ae1d`), the regenerated design segments
against `data/design/MD5SUMS`, and the truth files of `gen_sens.py` against `data/sens_truth/` (fixed seeds).

## Experiments

Every script writes into `$ROOT/out/`; the files of the article are in `results/` under the names given.

| Article | Board | Script | Result in `results/` |
| --- | --- | --- | --- |
| Table "acquisition time", Fig. "time per signal" | QCS8550 | `qcs8550/time8.sh` | `outchip8/time8.log`, `outchip8/t1..t5/` |
| | Pi 5 | `rpi5/pocket8_bench.sh`, `rpi5/chip8.sh` | `hailo/outp/pocket8_timing.txt`, `hailo/outp/pocket8/`, `hailo/outp/chip8_timing.txt`, `hailo/outp/prep2/timing.txt` |
| Table "kernel time" (ablation), Fig. "effective rate", Table "satellites per call", Sect. DP2 | QCS8550 | `qcs8550/design_hmx.sh` | `outchip8/design/hmx8.txt`, `outchip8/r2/strm.txt` |
| | Pi 5 | `rpi5/chip8.sh` | `outchip8/design/hailo8.txt`, `hailo/outp/prep2/design.txt` |
| Fig. "call latency" | QCS8550 | `qcs8550/rpc_bench.sh` | `outchip/rpc_bench_c21.txt` |
| | Pi 5 | `rpi5/io_hef.sh` | `hailo/outp/io_lat.txt`, `hailo/outp/hef_load/hef_load.txt` |
| Table "runtime" (four-step DFT stages) | QCS8550 | `qcs8550/qnn_profile.sh` | `outchip8/design/qnn8_profile.txt` |
| Four-step DFT configurations (windows, precision) | QCS8550 | `qcs8550/qnn_sweep.sh` | `outchip8/sweep_*`, `outchip8/sweep_summary.txt` |
| Discussion: FFT search on the CPU | QCS8550 | `qcs8550/fft8_cpu.sh` | `outchip8/design/fft8_cpu.txt` |
| Table "integration time K" | QCS8550 | `qcs8550/dwell_qcs.sh` | `outchip8/dwell_qcs.log`, `outchip8/dwell/` |
| | Pi 5 | `rpi5/dwell_pi.sh` | `hailo/outp/dwell_pi.log`, `hailo/outp/dwell/`, `hailo/outp/dwell_pi_circ.log` |
| Fig. and Table "sensitivity" | QCS8550 | `qcs8550/sens8.sh` | `outchip8/sens8/` |
| | Pi 5 | `rpi5/sens8.sh` | `hailo/outp/sens8/`, `hailo/outp/prep2/sens/` |
| Table "detections on the recording" | both | per-PRN files of the timing runs | `outchip8/t*/acq_*.txt`, `hailo/outp/pocket8/t*/`, `hailo/outp/prep2/t10_1.txt` |
| Fig. and Table "Monte Carlo" | QCS8550, then Pi 5 | `qcs8550/mc.sh`; `DUMP=1 qcs8550/mc.sh` + `rpi5/mc_hailo.sh` | `outchip8/mc/roc_K*.csv`, `hailo/outp/mc/` |

Timing figures depend on the board state: run with nothing else on the board, and the Pi 5 with the `performance`
governor.

## Tables and figures from the results

```bash
pip install numpy scipy matplotlib
python3 analysis/make_time8.py figures                 # Fig. time per signal (values of Table "acquisition time")
python3 analysis/make_figs.py results figures          # Fig. call latency, effective rate, satellites per call
python3 analysis/make_sens8.py results figures         # Fig. sensitivity
python3 analysis/mc_chip8.py figures/mc_chip.pdf       # Table and Fig. Monte Carlo (HMX)
python3 analysis/mc_chip8.py --hailo                   # Monte Carlo with the Hailo-8 statistics
python3 analysis/mc_merge_hailo.py results/outchip8/mc/roc_K1.csv results/hailo/outp/mc/mc1_hailo.csv out.csv
python3 analysis/count_fourstep_macs.py build/PocketSDR-NPU/lib/build A B Kc R   # MACs of the four-step DFT network
```

## Notes

* **Prebuilt files.** `prebuilt/hailo8/*.hef` are the networks used for every Hailo-8 number of the article;
  `prebuilt/qcs8550/libgnss_hmx_skel.so` is the 8-MHz Hexagon library built from `src/` (the article's experiments
  used builds of the same source; its `.comment` section, which held the build paths, is blanked).
  `prebuilt/MD5SUMS` lists them.
* **Recompiling the Hailo-8 networks.** The Dataflow Compiler calibrates the quantization on 12 segments of
  4.096-MHz complex int16 samples (`REC`). `src/tools/prep_if.c` writes such samples from the recording
  (`prep_if <first12s.bin> c4 29 0 0.25 0.25` -> `c4_0dB.sc16`), but the exact calibration file of the article was
  written by an earlier version of this tool that was not kept. A recompiled HEF therefore implements the same
  network with possibly different quantization scales, and is not byte-identical to `prebuilt/hailo8/`.
* **Segments.** All chip-rate searches read the 8-MHz samples that Pocket SDR's own decimation produces
  (`dec_dump`), so both searches see the same input. `data/design/dec8_29.bin` holds the 29 segments of 0.25-s
  spacing from the start of the recording, `dec8_t10.bin` the protocol segment at 10 s.
* **Random seeds.** `gen_sens.py` (PocketSDR-NPU) and `gnss_hmx_eval roc` use fixed seeds; the Monte Carlo of the
  Hailo-8 searches the very signals of the QCS8550 run (`GNSS_EVAL_DUMP`).
* **Paths.** Board paths come from `$ROOT/env.sh`, written by the setup scripts. The logs in `results/` were
  produced with earlier paths on the boards; only the paths differ.

## Third-party code and data

* PocketSDR-NPU / Pocket SDR, Copyright (c) 2021-2026 T. Takasu, BSD 2-clause license: downloaded at build time;
  `src/pocketsdr/dec_dump.c` and the `-tacq` patch are derived from its `test/src/bench_sdr_acq.c`. See `NOTICE`.
* The IF recording is the public data set of PocketSDR-NPU (https://www.taroz.net/ifdata/).
* Hexagon SDK, HexKL, QNN SDK, HailoRT and the Hailo Dataflow Compiler are not included.

## License

MIT (see `LICENSE`), except the files derived from Pocket SDR (BSD 2-clause, see `NOTICE`).
