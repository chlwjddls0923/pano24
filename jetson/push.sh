#!/bin/bash
# Mac -> Jetson: 코드와 입력 사진만 보낸다 (정답 hidden/ 제외).
set -e
: "${JETSON:?export JETSON=사용자@호스트 먼저}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST=${JETSON_DIR:-choi}
ssh "$JETSON" "mkdir -p $DEST/data/train/sets"
rsync -az --delete --exclude __pycache__ "$ROOT/c" "$ROOT/python" "$ROOT/scripts" "$ROOT/jetson" "$JETSON:$DEST/"
rsync -az --include '*/' --include 'public/***' --exclude '*' "$ROOT/data/train/sets/" "$JETSON:$DEST/data/train/sets/"
echo "pushed to $JETSON:$DEST"
