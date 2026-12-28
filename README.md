# GPS L1 C/A acquisition on NPUs with chip-rate circulant matrices

![License: MIT](https://img.shields.io/badge/license-MIT-blue)
![Platform: Hexagon](https://img.shields.io/badge/NPU-Hexagon%20v73%20HMX-orange)
![Platform: Hailo-8](https://img.shields.io/badge/NPU-Hailo--8-purple)

Code, compiled networks, input segments and raw results of the article
*NPU-Accelerated GPS L1 C/A Acquisition via Chip-Rate Circulant Matrix Multiplication*.

NPUs multiply integer matrices fast, so we write the whole code-phase search as such a product. The samples are first
summed over the C/A chips, which shrinks the code matrix of each satellite to 1023 × 1023 entries at any sampling
rate. The codes of all 32 satellites then stay on the chip and share one input.

```mermaid
flowchart LR
  x["samples<br/>K dwells"] --> z["sums over the chips<br/>P sub-chip phases"]
  z --> d["Doppler correction<br/>J bins, int8"]
  d --> m["matrix product<br/>Y · C (1023 × 1023)"]
  c["codes of 32 satellites<br/>resident on the chip"] --> m
  m --> p["power,<br/>sum over dwells"] --> k["peak per satellite"]
```

## Results

One search of 32 satellites at 8 MHz with 20 ms of signal and 21 Doppler bins:

| Search | QCS8550 (Hexagon) | Raspberry Pi 5 + Hailo-8 |
| --- | ---: | ---: |
| **Chip-rate circulant, NPU (this work)** | **53.5 ms** | **126 ms** |
| FFT search tuned for C/A, CPU | 374.6 ms | 277.4 ms |
| Four-step DFT, NPU | 604 ms | 745 ms |
| Pocket SDR, CPU | 815 ms | 1663 ms |

All searches detect the same seven satellites on the public recording. The time of the first and the last two rows is
the mean of five benchmark runs, that of the FFT search the median over 29 segments.

## Repository

| Folder | Content |
| --- | --- |
| [`src/hexagon`](src/hexagon) | Hexagon kernel (`gnss_chip_dsp.c`) and its host programs |
| [`src/hailo`](src/hailo) | Hailo-8 network generator (`circ_chip.py`) and host programs |
| [`src/qnn`](src/qnn), [`src/cpu`](src/cpu), [`src/pocketsdr`](src/pocketsdr) | baselines: four-step DFT on Hexagon, FFT search on the CPU, Pocket SDR helpers |
| [`scripts`](scripts) | build, board set-up, and one script per experiment |
| [`analysis`](analysis) | figures and tables from the raw results |
| [`prebuilt`](prebuilt) | compiled Hailo-8 networks and Hexagon library |
| [`data`](data) | 20-ms input segments and truth files |
| [`results`](results) | raw logs of every experiment |

## Quick start

**Figures from the raw results** (any computer, under a minute):

```bash
pip install numpy matplotlib
python3 analysis/fig_time.py results figures        # search time, batching
python3 analysis/fig_detection.py results figures   # sensitivity, recording, Monte Carlo
```

**Search on a board** with the prebuilt files:

```bash
cp config.example.sh config.sh        # SDK paths and board hosts
scripts/setup_rpi5.sh                 # or scripts/setup_qcs8550.sh
scripts/get_data.sh pi                # or qcs
# then, on the board, in $PI_ROOT or $QCS_ROOT:
scripts/chip8.sh                      # Raspberry Pi 5 + Hailo-8
scripts/time8.sh                      # QCS8550
```

[`docs/REPRODUCE.md`](docs/REPRODUCE.md) lists the requirements, the build steps and the script behind each result.

## License

MIT (see [`LICENSE`](LICENSE)), with two exceptions:

* The files derived from [Pocket SDR](https://github.com/tomojitakasu/PocketSDR) keep its BSD 2-clause license
  (see [`NOTICE`](NOTICE)).
* `prebuilt/qcs8550/libgnss_hmx_skel.so` contains binary code of Qualcomm's Hexagon Kernel Library under
  [its own license](prebuilt/qcs8550/HexKL_LICENSE.txt); it runs only on Qualcomm chipsets.

The benchmark, the recording and the four-step DFT for the Hailo-8 come from
[PocketSDR-NPU](https://github.com/taroz/PocketSDR-NPU).
