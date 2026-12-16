# Common settings of the scripts in scripts/ (sourced, not executed).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$REPO/build"
if [ -f "$REPO/config.sh" ]; then source "$REPO/config.sh"; else source "$REPO/config.example.sh"; fi
qcs() { ssh "$QCS_HOST" "$@"; }
pi() { ssh "$PI_HOST" "$@"; }
