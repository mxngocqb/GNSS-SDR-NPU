# Monte Carlo on the Hailo-8 (2026-12-14): chip-rate network m93P32_K{1,5,20} on the samples of outchip8/mc (regenerated on the
# QCS8550 with gnss_hmx_eval roc, GNSS_EVAL_DUMP, same seeds), mc_hailo on the Pi; hailo stats in place of the hmx rows
# (roc_K*_hailo.csv), analysed with mc_chip8.py (paths changed). "HMX" columns = Hailo-8.
| K | FFT Pd=0.5 | FFT Pd=0.9 | Hailo Pd=0.5 | Hailo Pd=0.9 | diff at 0.9 [95% CI] | undefined | ratio Hailo/FFT | FA fft / hailo (absent) |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| 1 | 44.08 | 45.84 | 43.85 | 45.74 | -0.10 [-0.21, +0.00] | 0 | 1.0186 ± 0.116 | 47 / 42 (47600) |
| 5 | 37.86 | 39.61 | 37.74 | 39.55 | -0.06 [-0.15, +0.14] | 0 | 1.0180 ± 0.090 | 41 / 38 (42000) |
| 20 | 33.29 | 34.85 | 33.55 | 34.99 | +0.14 [+0.05, +0.38] | 0 | 1.0253 ± 0.079 | 41 / 14 (42000) |
