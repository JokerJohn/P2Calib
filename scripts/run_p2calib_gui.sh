#!/usr/bin/env bash
# Launch the P2Calib workbench inside its conda environment.
set -euo pipefail

ENV_NAME="${P2CALIB_ENV:-p2calib}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found in PATH." >&2
  exit 1
fi

cd "${REPO_ROOT}"
exec conda run --no-capture-output -n "${ENV_NAME}" python -m p2calib gui "$@"
