#!/bin/bash
# Jetson: 세트를 하나씩 순서대로 실행하고 시간을 잰다 (run_eval.py 와 같은 측정: 명령 시작~종료 wall clock).
# guest 계정은 공용이라 run_eval.py(같은 사용자의 새 프로세스를 모두 종료)는 쓰지 않는다. 채점은 Mac에서.
# usage: bash jetson/bench.sh OUTDIR [set ids...]
#   다른 버전: ENTRY=src_fast/stitch.py (v1 CPU 병렬), ENTRY=src_fast/stitch_gpu.py GPU_PARTS=render (v2), ENTRY=src_fast/stitch_gpu.py (v3)
set -e
cd "$(dirname "$0")/.."
OUT=${1:?OUTDIR}; shift || true
mkdir -p "$OUT"
{ date; echo "power: $(cat /var/lib/nvpmodel/status)"; head -1 /etc/nv_tegra_release; nproc; free -h | head -2
  ${PY:=.venv/bin/python} -c "import cv2,numpy,scipy,sys;print(sys.version.split()[0],cv2.__version__,numpy.__version__,scipy.__version__)"; } > "$OUT/env.txt" 2>&1
cat "$OUT/env.txt"
grep -q "pmode:0002" /var/lib/nvpmodel/status || echo "WARNING: 전원 모드가 MAXN_SUPER(2)가 아님. 공식 조건과 다른 측정" | tee -a "$OUT/env.txt"
SETS=${SETS:-data/train/sets}
export SETS ENTRY=${ENTRY:-src/stitch.py}
IDS=${@:-$(ls $SETS)}
# 측정 중 5초마다 온도·팬·전력 기록 (이 스크립트가 띄운 기록기만 끝날 때 멈춘다)
bash jetson/temp.sh --header > "$OUT/thermal.csv"
( while true; do bash jetson/temp.sh >> "$OUT/thermal.csv"; sleep 5; done ) &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null' EXIT
export PY
$PY - "$OUT" $IDS <<'P'
import json, os, subprocess, sys, time
out, ids = sys.argv[1], sys.argv[2:]
rows = []
for s in ids:
    png = os.path.join(out, f"{s}.png")
    if os.path.exists(png): os.remove(png)
    cmd = [os.environ.get("PY", ".venv/bin/python"), os.environ["ENTRY"], "--images", os.path.join(os.environ.get("SETS", "data/train/sets"), s, "public", "images"), "--out", png]
    t0 = time.perf_counter()
    with open(os.path.join(out, f"{s}.log"), "w") as log:
        try:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=300).returncode
            status = "ok" if rc == 0 and os.path.exists(png) else f"error({rc})"
        except subprocess.TimeoutExpired:
            status = "timeout"
    sec = time.perf_counter() - t0
    rows.append({"set": s, "seconds": round(sec, 2), "status": status})
    print(f"{s}  {status:8s} {sec:7.1f} s", flush=True)
t = [r["seconds"] if r["status"] == "ok" else 300.0 for r in rows]
json.dump({"limit_s": 300.0, "mean_seconds": round(sum(t) / len(t), 2), "sets": rows}, open(os.path.join(out, "summary.json"), "w"), indent=2)
print(f"mean time {sum(t)/len(t):.1f} s")
P
kill $LOGGER 2>/dev/null
python3 - "$OUT/thermal.csv" <<'T'
import csv, sys
r = list(csv.DictReader(open(sys.argv[1])))
if r:
    mx = lambda k: max(float(x[k]) for x in r if x[k] not in ("", "-1"))
    print(f"thermal: samples {len(r)}  max cpu {mx('cpu_c'):.0f}C  gpu {mx('gpu_c'):.0f}C  tj {mx('tj_c'):.0f}C  fan pwm max {mx('fan_pwm'):.0f}  power max {mx('power_w'):.1f}W")
T
