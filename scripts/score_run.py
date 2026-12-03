"""Jetson 결과 폴더를 Mac에서 채점해 CSV 한 줄씩 모은다(score.py 사용, 정답은 Mac에만 있음).

usage: python scripts/score_run.py OUT.csv 이름:RUN_DIR:SETS_DIR [...] [--jobs 4]
"""
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = sys.argv[1:]
jobs = int(args[args.index("--jobs") + 1]) if "--jobs" in args else 4
if "--jobs" in args:
    del args[args.index("--jobs"):args.index("--jobs") + 2]
out, specs = args[0], [a.split(":") for a in args[1:]]


def score(t):
    name, run, sets, r = t
    s = r["set"]
    js = os.path.join(run, f"{s}.json")
    if os.path.exists(js):
        os.remove(js)                      # 예전 채점 결과를 쓰지 않는다
    if r["status"] == "ok":
        subprocess.run([sys.executable, "score.py", "--set", os.path.join(sets, s), "--pred", os.path.join(run, f"{s}.png"), "--json", js],
                       cwd=os.path.join(ROOT, "data", "challenge"), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        d = json.load(open(js))
        return [name, s, r["seconds"], r["status"], d["score"], d["psnr"], d["lpips"], d["tilt_deg"]]
    return [name, s, r["seconds"], r["status"], 0.0, "", "", ""]


todo = []
for name, run, sets in specs:
    run, sets = os.path.abspath(run), os.path.abspath(sets)
    todo += [(name, run, sets, r) for r in json.load(open(os.path.join(run, "summary.json")))["sets"]]
with ThreadPoolExecutor(jobs) as ex:
    rows = list(ex.map(score, todo))
rows.sort(key=lambda r: (r[0], r[1]))
with open(out, "w", newline="") as fh:
    csv.writer(fh).writerows([["data", "set", "seconds", "status", "quality", "psnr", "lpips", "tilt_deg"]] + rows)
for name in dict.fromkeys(r[0] for r in rows):
    q = [r[4] for r in rows if r[0] == name]; t = [r[2] for r in rows if r[0] == name]
    tl = [r[7] for r in rows if r[0] == name and r[7] != ""]
    print(f"{name:16s} n {len(q):3d}  quality mean {sum(q)/len(q):.2f} min {min(q):.2f}  time mean {sum(t)/len(t):.2f} max {max(t):.1f}  tilt max {max(tl):.2f}")
