# Results

Raw outputs of the experiments, as written on the boards (home directories shortened to `~`). The scripts behind each
file are listed in [`docs/REPRODUCE.md`](../docs/REPRODUCE.md).

* `qcs8550/` - Qualcomm QCS8550 at 8 MHz: search time (`time8/`), kernel and batching (`design/`), dwells (`dwell*`),
  sensitivity (`sens8/`), Monte Carlo (`mc/`), variants of the four-step DFT (`fourstep_sweep/`), and runs at
  4.096 MHz (`rate_4096kHz/`)
* `rpi5/` - Raspberry Pi 5 + Hailo-8: PocketSDR-NPU (`pocket8*`), circulant search (`prep2/`), dwells (`dwell*`),
  sensitivity (`sens8/`, `prep2/sens/`), Monte Carlo (`mc/`), cost of a frame and of loading (`io_lat.txt`, `hef_load/`)

Per-satellite files (`acq_*.txt`, `res_*.txt`) follow Pocket SDR's `bench_sdr_acq -o`: signal, PRN, detected (above
34 dB-Hz), C/N0 (dB-Hz), Doppler bin, code offset (samples), Doppler (Hz), code phase (ms), peak, check value and,
for the circulant search, the segment index.
