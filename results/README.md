# Results

Raw outputs of the experiments of the article, as written on the boards (see the experiment table of the main
README for the script of each file). Home directories in the logs are shortened to `~`.

* `outchip8/` - QCS8550 at 8 MHz: protocol timing (`time8.log`, `t1..t5/`), design measurements (`design/`, `r2/`),
  integration time (`dwell_qcs.log`, `dwell/`), sensitivity (`sens8/`), Monte Carlo (`mc/`), four-step DFT
  configurations (`sweep_*`).
* `outchip/` - QCS8550 FastRPC call cost (`rpc_bench_c21.txt`, 4.096-MHz kernel).
* `hailo/outp/` - Raspberry Pi 5 + Hailo-8: PocketSDR-NPU timing (`pocket8_timing.txt`, `pocket8/`), chip-rate
  search (`chip8_timing.txt`, `prep2/`), integration time (`dwell_pi.log`, `dwell/`, `dwell_pi_circ.log`),
  sensitivity (`sens8/`, `prep2/sens/`), Monte Carlo (`mc/`), frame and load cost (`io_lat.txt`, `hef_load/`).

Per-PRN files (`acq_<backend>.txt` of `acq_bench.sh`, `res_<C/N0>.txt` of the sensitivity runs, and the outputs of
`chip8_hmx` / `chip8_run`) share the line format of Pocket SDR's `bench_sdr_acq -o`: signal, PRN, detected (C/N0 above
34 dB-Hz), C/N0 (dB-Hz), Doppler bin, code offset (samples), Doppler (Hz), code phase (ms), peak, then a check value
and, for the chip-rate programs, the segment index.
