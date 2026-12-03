#!/bin/bash
# 이 장치에 맞게 C 코드와 GPU 커널을 컴파일한다 (장치마다 한 번, 인터넷 불필요). 다른 파이썬: PY=... bash build.sh
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}
$PY python/native.py --build
$PY python/render_gpu.py --build || echo "GPU 커널 컴파일 실패: 실행할 때 다시 시도하고, 안 되면 CPU로 계산"
$PY python/stitch_gpu.py --prefetch-list || true    # 첫 실행 때 미리 읽을 라이브러리 목록 (Linux)
