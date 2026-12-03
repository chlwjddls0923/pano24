"""진단용: 실행 결과(summary.csv)와 정답 포즈 렌더 점수를 세트별로 비교한다.

usage: python scripts/compare_oracle.py RUN_DIR SETS_DIR [--jobs 4]
  RUN_DIR/summary.csv(set,seconds,quality)를 읽고, 세트마다 정답 포즈로 렌더해 채점한 뒤
  RUN_DIR/oracle.csv(set,seconds,quality,oracle,gap)를 쓴다. gap = oracle - quality (기하 추정으로 잃은 점수).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("run_dir"); ap.add_argument("sets_dir")
ap.add_argument("--jobs", type=int, default=4)
a = ap.parse_args()
run_dir, sets_dir = os.path.abspath(a.run_dir), os.path.abspath(a.sets_dir)
rows = [r for r in csv.reader(open(os.path.join(run_dir, "summary.csv"))) if r]
odir = os.path.join(run_dir, "oracle"); os.makedirs(odir, exist_ok=True)


def oracle(sid):
    png, js = os.path.join(odir, f"{sid}.png"), os.path.join(odir, f"{sid}.json")
    if not os.path.exists(js):
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "dev_oracle.py"), os.path.join(sets_dir, sid), png,
                        "--set", "threads=1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        subprocess.run([sys.executable, "score.py", "--set", os.path.join(sets_dir, sid), "--pred", png, "--json", js],
                       cwd=os.path.join(ROOT, "data", "challenge"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return json.load(open(js))["score"]


with ThreadPoolExecutor(a.jobs) as ex:
    orc = list(ex.map(oracle, [r[0] for r in rows]))
out = [(r[0], float(r[1]), float(r[2]), o, round(o - float(r[2]), 2)) for r, o in zip(rows, orc)]
with open(os.path.join(run_dir, "oracle.csv"), "w", newline="") as fh:
    csv.writer(fh).writerows([("set", "seconds", "quality", "oracle", "gap")] + out)
gaps = sorted(out, key=lambda x: -x[4])
n = len(out)
print(f"sets {n}  mean quality {sum(x[2] for x in out)/n:.2f}  mean oracle {sum(x[3] for x in out)/n:.2f}  "
      f"mean gap {sum(x[4] for x in out)/n:.2f}  gap>1: {sum(x[4] > 1 for x in out)}  gap>5: {sum(x[4] > 5 for x in out)}")
print("largest gaps:", ", ".join(f"{x[0]} {x[2]:.1f}/{x[3]:.1f}" for x in gaps[:8]))
