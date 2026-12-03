#!/bin/bash
# 처음 한 번: 파이썬 환경(.venv)을 만들고 C 코드와 GPU 커널을 이 장치에 맞게 컴파일한다. (Mac, Jetson)
# 이미 있는 파이썬을 쓰려면: PY=/경로/python bash setup.sh   (패키지는 설치하지 않고 컴파일만 한다)
set -e
cd "$(dirname "$0")"
if [ -z "$PY" ]; then
  if [ ! -x .venv/bin/python ]; then
    for p in python3.12 python3.11 python3.10 python3.13 python3; do command -v $p >/dev/null && break; done
    $p -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 13))' || { echo "파이썬 3.10~3.13이 필요합니다 ($p)"; exit 1; }
    $p -m venv .venv
  fi
  PY=.venv/bin/python
  $PY -m pip install -q -r requirements.txt
fi
$PY python/native.py --build || echo "C 컴파일 실패: numpy로 계산합니다(느림). gcc 또는 clang을 설치한 뒤 다시 실행하세요"
if [ "$(uname)" = Linux ]; then $PY python/render_gpu.py --build || echo "GPU 커널 준비 실패: CPU로 계산합니다(느림)"; fi
echo "준비 끝. 실행: bash run.sh 사진폴더 결과.png"
