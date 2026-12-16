# Copy to config.sh and edit. Sourced by every script in scripts/.
# The scripts log in with ssh keys (ssh-copy-id); they never handle passwords.

# ---------------------------------------------------------------- build machine (Linux x86-64)
# Hexagon SDK 6.x with Hexagon Tools 19.0.04 and the Hexagon Kernel Library (HexKL) add-on
HEXAGON_SDK_ROOT="${HEXAGON_SDK_ROOT:-$HOME/Qualcomm/Hexagon_SDK/6.4.0.2}"
HEXKL_ROOT="${HEXKL_ROOT:-$HOME/Qualcomm/hexkl-addon}"
HEXAGON_ARCH="${HEXAGON_ARCH:-v73}"
HEXAGON_TOOLS="${HEXAGON_TOOLS:-19.0.04}"
# Qualcomm AI Engine Direct (QNN) SDK 2.36 (four-step DFT baseline on the Hexagon NPU)
QNN_SDK_ROOT="${QNN_SDK_ROOT:-$HOME/Qualcomm/qairt/2.36.0.250627}"
# Python of a virtual environment with the Hailo Dataflow Compiler 3.34 (only to recompile the HEFs)
HAILO_DFC_PYTHON="${HAILO_DFC_PYTHON:-$HOME/venvs/hailo_dfc/bin/python}"

# ---------------------------------------------------------------- boards
# Qualcomm QCS8550 (Ubuntu 22.04): Hexagon NPU experiments
QCS_HOST="${QCS_HOST:-root@qcs8550.local}"
QCS_ROOT="${QCS_ROOT:-/data/chipacq}"
# Raspberry Pi 5 + Hailo-8 AI HAT+ (Debian 13, kernel 6.18, HailoRT 4.23): Hailo-8 experiments
PI_HOST="${PI_HOST:-pi@raspberrypi.local}"
PI_ROOT="${PI_ROOT:-/home/pi/chipacq}"

# PocketSDR-NPU (BSD 2-clause), fetched by scripts/setup_*.sh
PSDR_NPU_URL="${PSDR_NPU_URL:-https://github.com/taroz/PocketSDR-NPU}"
PSDR_NPU_REF="v1.0"   # tag of the article (commit de0c6b08685415eb4d67897b5424cbfd11ba4a95)
