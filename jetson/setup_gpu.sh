#!/bin/bash
# Jetson: GPU 버전(src_fast/stitch_gpu.py) 실행 환경 추가 (setup.sh 다음에 한 번).
# torch·CuPy 없이 cuda-python 만 쓴다. CUDA 커널은 이 장치에 맞게 미리 컴파일해 weights/gpu/pano_sm*.cubin 으로 둔다.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
$PY -m pip install -q cuda-python
$PY src_fast/render_gpu.py --build
