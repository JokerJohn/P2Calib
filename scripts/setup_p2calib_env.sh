#!/usr/bin/env bash
# Create the conda environment of P2Calib (default name: p2calib).
set -euo pipefail

ENV_NAME="${P2CALIB_ENV:-p2calib}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found in PATH." >&2
  exit 1
fi

INSTALLER="conda"
if command -v mamba >/dev/null 2>&1; then
  INSTALLER="mamba"
fi

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "Conda environment '${ENV_NAME}' already exists; updating it."
  "${INSTALLER}" env update -n "${ENV_NAME}" -f "${REPO_ROOT}/environment.yml"
else
  echo "Creating conda environment '${ENV_NAME}'..."
  "${INSTALLER}" env create -n "${ENV_NAME}" -f "${REPO_ROOT}/environment.yml"
fi

echo "Validating imports..."
conda run -n "${ENV_NAME}" python -c "import cv2, numpy, open3d, PySide6, yaml; \
print('opencv', cv2.__version__, '| aruco', hasattr(cv2, 'aruco')); \
print('numpy', numpy.__version__); print('open3d', open3d.__version__); \
print('PySide6', PySide6.__version__); print('pyyaml', yaml.__version__)"

cat <<MSG

Environment '${ENV_NAME}' is ready. Launch the workbench with
  scripts/run_p2calib_gui.sh
or
  conda activate ${ENV_NAME} && python -m p2calib
MSG
