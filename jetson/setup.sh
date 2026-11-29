#!/bin/bash
# Jetson: ~/choi/.venv 만들기 (처음 한 번). 시스템 python3.10 사용.
set -e
cd "$(dirname "$0")/.."
echo "== system"; head -1 /etc/nv_tegra_release; nproc; free -h | head -2; cat /var/lib/nvpmodel/status
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q "numpy<2.3" scipy opencv-python-headless threadpoolctl
.venv/bin/python -c "import cv2,numpy,scipy;print('cv2',cv2.__version__,'numpy',numpy.__version__,'scipy',scipy.__version__)"
