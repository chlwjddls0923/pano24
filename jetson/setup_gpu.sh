#!/bin/bash
# Jetson: GPU 버전(src_fast/stitch_gpu.py) 실행 환경 추가 (setup.sh 다음에 한 번).
# torch·CuPy 없이 cuda-python 만 쓴다. CUDA 커널은 이 장치에서 미리 컴파일해 weights/gpu/pano_sm*.cubin 으로 둔다
# (평가 때 컴파일 시간이 들어가지 않게). 다른 파이썬 환경에 설치하려면 PY=.../python 을 준다.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
# 장치의 CUDA 버전에 맞는 cuda-python 을 고른다 (JetPack 6 = CUDA 12, JetPack 7 = CUDA 13)
VER=$(ls -d /usr/local/cuda-[0-9]*.[0-9]* 2>/dev/null | sed 's/.*cuda-//' | sort -V | tail -1)
MAJOR=${VER%%.*}
[ -n "$MAJOR" ] || { echo "CUDA 를 찾지 못함: GPU 없이 CPU 로만 동작합니다"; exit 1; }
$PY -m pip install -q "cuda-python==${MAJOR}.*"
# 커널 컴파일러(NVRTC)가 시스템에 없으면 같은 버전의 pip 패키지를 쓴다
ldconfig -p | grep -q "libnvrtc.so.${MAJOR}" || $PY -m pip install -q "nvidia-cuda-nvrtc-cu${MAJOR}==${VER}.*"
$PY src_fast/render_gpu.py --build
