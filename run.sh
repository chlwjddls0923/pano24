#!/bin/bash
# usage: bash run.sh 사진폴더 결과.png     세트 하나
#        bash run.sh                       data/ 아래의 모든 세트 → results/세트이름.png
cd_root="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-$([ -x "$cd_root/.venv/bin/python" ] && echo "$cd_root/.venv/bin/python" || echo python3)}
if [ $# -eq 2 ]; then exec "$PY" "$cd_root/python/stitch_gpu.py" --images "$1" --out "$2"; fi
[ $# -eq 0 ] || { sed -n 2,3p "$0"; exit 1; }
DATA=${DATA:-$cd_root/data}; n=0
photos() { ls "$1" 2>/dev/null | grep -ciE '\.(jpe?g|png)$'; }
for t in "$DATA"/*/; do
  t=${t%/}; s=${t##*/}; d=
  for c in "$t/public/images" "$t/images" "$t"; do [ "$(photos "$c")" -gt 0 ] && { d=$c; break; }; done
  [ -n "$d" ] || continue
  n=$((n + 1)); a=$(date +%s)
  [ "$(photos "$d")" -eq 24 ] || echo "주의: $s 의 사진이 24장이 아니라 $(photos "$d")장입니다"
  mkdir -p "$cd_root/results"; rm -f "$cd_root/results/$s.png"
  "$PY" "$cd_root/python/stitch_gpu.py" --images "$d" --out "$cd_root/results/$s.png" > "$cd_root/results/$s.log" 2>&1
  if grep -q "wrote fallback" "$cd_root/results/$s.log" || [ ! -s "$cd_root/results/$s.png" ]; then r="실패 (results/$s.log 확인)"; else r=완료; fi
  echo "$s: $r 약 $(( $(date +%s) - a ))초"
done
[ $n -gt 0 ] || echo "사진이 없습니다. data/README.md 를 보세요"
