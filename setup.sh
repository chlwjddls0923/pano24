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
if [ "$(uname)" = Linux ]; then
  # GPU 커널 컴파일러(libnvrtc)가 시스템에 없는 장치(JetPack 6)는 같은 CUDA 버전의 pip 패키지를 .venv 에 넣는다
  V=$(ls -d /usr/local/cuda-[0-9]*.[0-9]* 2>/dev/null | sed 's/.*cuda-//' | sort -V | tail -1)
  if [ -n "$V" ] && [ "$PY" = .venv/bin/python ] && ! /sbin/ldconfig -p | grep -q "libnvrtc.so.${V%%.*}"; then
    $PY -m pip install -q "nvidia-cuda-nvrtc-cu${V%%.*}==$V.*" || true
  fi
  R=$($PY python/render_gpu.py --build 2>&1 | tail -1)
  case "$R" in "gpu ok"*) echo "GPU 준비됨";; *) echo "GPU를 쓸 수 없어 CPU로 계산합니다(느림): $R";; esac
fi
echo "준비 끝. 실행: bash run.sh 사진폴더 결과.png"
[ "$(uname)" = Linux ] && $PY python/stitch_gpu.py --prefetch-list > /dev/null 2>&1 || true   # 첫 실행 때 미리 읽을 라이브러리 목록
