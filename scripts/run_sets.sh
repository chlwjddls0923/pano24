#!/bin/bash
# 세트 여러 개를 하나씩 돌리고 시간·점수를 기록한다 (개발용, Mac·Jetson 공용).
# 공식 측정은 data/challenge/run_eval.py 를 쓴다(같은 사용자의 새 프로세스를 모두 죽이므로 전용 터미널에서).
# usage: scripts/run_sets.sh OUTDIR [SETS_DIR] [set ids...]
#   예: scripts/run_sets.sh runs/mac_v2                 # data/train/sets 전체
#       scripts/run_sets.sh runs/x data/train/sets t01 t05
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$ROOT/.venv/bin/python}
OUT=$1; SETS=${2:-$ROOT/data/train/sets}; shift $(( $# >= 2 ? 2 : 1 ))
IDS=${@:-$(ls "$SETS")}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); SETS=$(cd "$SETS" && pwd)
for s in $IDS; do
  t0=$(python3 -c 'import time;print(time.time())')
  "$PY" "$ROOT/python/stitch.py" --images "$SETS/$s/public/images" --out "$OUT/$s.png" > "$OUT/$s.log" 2>&1 || echo "FAIL $s"
  t1=$(python3 -c 'import time;print(time.time())')
  sec=$(python3 -c "print(round($t1-$t0,1))")
  (cd "$ROOT/data/challenge" && "$PY" score.py --set "$SETS/$s" --pred "$OUT/$s.png" --json "$OUT/$s.json" > /dev/null 2>&1) || true
  q=$(python3 -c "import json;print(json.load(open('$OUT/$s.json'))['score'])" 2>/dev/null || echo 0)
  echo "$s,$sec,$q" | tee -a "$OUT/summary.csv"
done
python3 - "$OUT/summary.csv" <<'P'
import sys
r=[l.strip().split(',') for l in open(sys.argv[1]) if l.strip()]
print(f"sets {len(r)}  mean time {sum(float(x[1]) for x in r)/len(r):.1f}s  mean quality {sum(float(x[2]) for x in r)/len(r):.2f}")
P
