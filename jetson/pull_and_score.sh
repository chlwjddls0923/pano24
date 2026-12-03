#!/bin/bash
# Jetson -> Mac: 결과 PNG·로그를 가져와 Mac에서 채점한다.
# usage: jetson/pull_and_score.sh runs/jetson_v2
set -e
: "${JETSON:?export JETSON=사용자@호스트 먼저}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST=${JETSON_DIR:-choi}
R=${1:?OUTDIR}
mkdir -p "$ROOT/$R"
rsync -az "$JETSON:$DEST/$R/" "$ROOT/$R/"
cd "$ROOT/data/challenge"
"$ROOT/.venv/bin/python" - "$ROOT/$R" "$ROOT/data/train/sets" <<'P'
import json, os, subprocess, sys
out, sets = sys.argv[1], sys.argv[2]
summ = json.load(open(os.path.join(out, "summary.json")))
tot_q = []; tot_t = []
for r in summ["sets"]:
    s = r["set"]; png = os.path.join(out, f"{s}.png"); js = os.path.join(out, f"{s}.json")
    q = 0.0
    if r["status"] == "ok":
        subprocess.run([sys.executable, "score.py", "--set", os.path.join(sets, s), "--pred", png, "--json", js],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        q = json.load(open(js))["score"]
    t = r["seconds"] if r["status"] == "ok" else summ["limit_s"]
    tot_q.append(q); tot_t.append(t)
    print(f"{s}  {r['status']:8s} {r['seconds']:7.1f}s  quality {q:.2f}")
print(f"mean time {sum(tot_t)/len(tot_t):.1f}s  mean quality {sum(tot_q)/len(tot_q):.2f}")
P
