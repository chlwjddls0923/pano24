"""합성 파노라마로 검증 세트 만들기 (make_set.py 기본 설정 = 평가 세트와 같은 조건).

usage: python scripts/make_val_sets.py --src data/s3d --out data/val_s3d --n 100 --seed 0
  --src 아래의 */full/rgb_rawlight.png(Structured3D) 또는 *.jpg/*.png 를 모두 후보로 삼고, 무작위로 n개를 고른다.
  세트 이름은 v000, v001, ... 이고 원본 경로는 out/index.csv 에 남긴다.
"""
import argparse
import csv
import glob
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

cands = sorted(glob.glob(os.path.join(a.src, "**", "full", "rgb_rawlight.png"), recursive=True))
if not cands:
    cands = sorted(glob.glob(os.path.join(a.src, "**", "*.jpg"), recursive=True) + glob.glob(os.path.join(a.src, "**", "*.png"), recursive=True))
rng = np.random.default_rng(a.seed)
pick = rng.choice(len(cands), size=min(a.n, len(cands)), replace=False)
os.makedirs(a.out, exist_ok=True)
rows = []
for k, idx in enumerate(pick):
    sid = f"v{k:03d}"
    dst = os.path.join(os.path.abspath(a.out), sid)
    if not os.path.exists(os.path.join(dst, "hidden", "gt.png")):
        subprocess.run([sys.executable, "make_set.py", "--erp", os.path.abspath(cands[idx]), "--out", dst,
                        "--seed", str(10000 + k)], cwd=os.path.join(ROOT, "data", "challenge"),
                       check=True, stdout=subprocess.DEVNULL)
    rows.append((sid, os.path.relpath(cands[idx], ROOT), 10000 + k))
    print(sid, cands[idx], flush=True)
with open(os.path.join(a.out, "index.csv"), "w", newline="") as fh:
    csv.writer(fh).writerows([("set", "source", "seed")] + rows)
