#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
# Override EDITOR_PYTHON to use another environment with PySide6, OpenCV, NumPy.
exec "${EDITOR_PYTHON:-/home/rasoul/anaconda3/envs/calibration/bin/python}" annotation_ui.py "$@"
