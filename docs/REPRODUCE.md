# Reproducing the experiments

## Requirements

**Build machine** (x86-64 Linux, Ubuntu 22.04 tested). Only needed to rebuild what is in `prebuilt/`:

* Hexagon SDK 6.4 with Hexagon Tools 19.0.04 and the Hexagon Kernel Library (HexKL) add-on
* Qualcomm AI Engine Direct (QNN) SDK 2.36, for the four-step DFT baseline (not prebuilt)
* Hailo Dataflow Compiler 3.34

**QCS8550** (Ubuntu 22.04): FastRPC user library (`/usr/lib/libcdsprpc.so`), `gcc`, `g++`, `libfftw3-dev`,
`python3-numpy`, ssh access as root.

**Raspberry Pi 5 + AI HAT+** (Debian 13): `hailo-all` (HailoRT 4.23), `build-essential`, `libfftw3-dev`,
`python3-numpy`, `unzip`. Set the CPU governor to `performance`. On kernel 6.18, the Hailo PCIe driver prints a warning
at every buffer mapping, which slows every frame: run `scripts/rpi5/hailo_pci_find_vma.patch.sh` as root on the board.

The SDKs are proprietary and not included. The set-up scripts download PocketSDR-NPU at its v1.0 tag.

## Steps

```bash
cp config.example.sh config.sh                   # SDK paths, QCS_HOST/QCS_ROOT, PI_HOST/PI_ROOT
ssh-copy-id <board>                              # the scripts use ssh keys

# 1. build (optional: prebuilt/ is used when build/ is empty)
scripts/build/build_hexagon.sh
scripts/build/build_qnn_models.sh                # four-step DFT baseline
REC=<c4_0dB.sc16> scripts/build/build_hailo_hefs.sh

# 2. set up the boards
scripts/setup_qcs8550.sh
scripts/setup_rpi5.sh

# 3. input data on each board (12 s of the recording, 576 MB; sensitivity data, 17 x 250 MB)
scripts/get_data.sh qcs
scripts/get_data.sh pi

# 4. run an experiment on the board and copy $ROOT/out back
ssh <board> $QCS_ROOT/scripts/time8.sh
```

`get_data.sh` checks every input against its MD5 sum or truth file.

## Experiments

| Experiment | QCS8550 (`scripts/qcs8550/`) | Raspberry Pi 5 (`scripts/rpi5/`) | Result in `results/` |
| --- | --- | --- | --- |
| Search time | `time8.sh` | `pocket8_bench.sh`, `chip8.sh` | `qcs8550/time8/`; `rpi5/pocket8*`, `rpi5/prep2/timing.txt` |
| FFT search on the CPU | `fft8_cpu.sh` | same program, four threads | `qcs8550/design/fft8_cpu.txt` (last two lines: Raspberry Pi 5) |
| Batching of satellites | `design_hmx.sh` | `chip8.sh` | `qcs8550/design/hmx8.txt`, `qcs8550/design/hailo8.txt` |
| Batching of dwells | `design_hmx.sh`, `dwell_qcs.sh` | `dwell_pi.sh` | `qcs8550/design/hmx8.txt`, `qcs8550/dwell*`; `rpi5/dwell*` |
| Kernel time, code tiles in DDR | `design_hmx.sh` | | `qcs8550/design/hmx8.txt`, `strm.txt` |
| Cost of a call | `rpc_bench.sh` | `io_hef.sh` | `qcs8550/rate_4096kHz/rpc_bench_c21.txt`; `rpi5/io_lat.txt`, `rpi5/hef_load/` |
| Stages of the four-step DFT | `qnn_profile.sh` | | `qcs8550/design/qnn8_profile.txt` |
| Variants of the four-step DFT | `qnn_sweep.sh` | | `qcs8550/fourstep_sweep/` |
| Sensitivity test | `sens8.sh` | `sens8.sh` | `qcs8550/sens8/`; `rpi5/sens8/`, `rpi5/prep2/sens/` |
| Monte Carlo test | `mc.sh` | `mc_hailo.sh`, on the signals of `DUMP=1 mc.sh` | `qcs8550/mc/`; `rpi5/mc/` |

Run nothing else on the board while timing.

## Analysis

| Script | Output |
| --- | --- |
| `fig_time.py results figures` | figures of the search time and of batching |
| `fig_detection.py results figures` | figures of the sensitivity test, the recording and the Monte Carlo test |
| `mc_chip8.py [--hailo]` | Monte Carlo table with bootstrap intervals and false alarms |
| `mc_merge_hailo.py <roc_K.csv> <mc_K_hailo.csv> <out.csv>` | puts the Hailo-8 statistics beside the FFT search |
| `fourstep_macs.py <PocketSDR-NPU>/lib/build A B Kc R` | number of MACs of the four-step DFT network |

## Notes

* The Hexagon library in `prebuilt/` is built from `src/`; its `.comment` section, which held build paths, is blank.
* The Dataflow Compiler calibrates the Hailo-8 networks on 12 segments of 4.096-MHz samples, written by
  `src/tools/prep_if.c`. The exact calibration file was not kept, so a recompiled network can have slightly different
  quantization scales. The networks in `prebuilt/hailo8/` are those of the article.
* Both searches see the same input: the circulant search reads the 8-MHz samples of Pocket SDR's own decimation
  (`src/pocketsdr/dec_dump.c`).
* The sensitivity data and the Monte Carlo signals use fixed seeds.
