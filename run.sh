#!/bin/bash
# usage: bash run.sh 사진폴더 결과.png     세트 하나
#        bash run.sh                       data/ 아래의 모든 세트 → results/세트이름.png
cd_root="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-$([ -x "$cd_root/.venv/bin/python" ] && echo "$cd_root/.venv/bin/python" || echo python3)}
if [ $# -eq 2 ]; then exec "$PY" "$cd_root/python/stitch_gpu.py" --images "$1" --out "$2"; fi
[ $# -eq 0 ] || { sed -n 2,3p "$0"; exit 1; }
DATA=${DATA:-$cd_root/data}; n=0
for d in "$DATA"/*/public/images "$DATA"/*/images; do
  [ -d "$d" ] || continue
  s=${d#"$DATA"/}; s=${s%%/*}; n=$((n + 1)); a=$(date +%s)
  mkdir -p "$cd_root/results"
  "$PY" "$cd_root/python/stitch_gpu.py" --images "$d" --out "$cd_root/results/$s.png" > "$cd_root/results/$s.log" 2>&1
  echo "$s: $([ -s "$cd_root/results/$s.png" ] && echo 완료 || echo 실패) 약 $(( $(date +%s) - a ))초"
done
[ $n -gt 0 ] || echo "사진이 없습니다. data/README.md 를 보세요"
