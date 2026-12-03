"""진단용: 정답 포즈·화각으로 렌더한 결과(렌더 단계만의 상한). 정답(hidden/)을 읽으므로 제출 코드에는 쓰지 않는다.

usage: python scripts/dev_oracle.py SET_DIR OUT.png [--set key=value ...]
"""
import argparse
import ast
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "legacy", "src_cpu"))
from geom import pose_to_R, hfov_to_f        # noqa: E402
from render import prep_photo, estimate_gains, render_erp   # noqa: E402
from stitch import CFG                      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("set_dir"); ap.add_argument("out")
ap.add_argument("--set", action="append", default=[])
a = ap.parse_args()
cfg = dict(CFG)
for kv in a.set:
    k, v = kv.split("=", 1); cfg[k] = ast.literal_eval(v)

tp = json.load(open(os.path.join(a.set_dir, "hidden", "true_poses.json")))
img_dir = os.path.join(a.set_dir, "public", "images")
shots = tp["shots"]
imgs = [cv2.imread(os.path.join(img_dir, s["image"])) for s in shots]
prep = [prep_photo(im) for im in imgs]
lins = [p[0] for p in prep]; sats = [p[1] for p in prep]; clips = [p[2] for p in prep]
Rs = np.array([pose_to_R(s["yaw_deg"], s["pitch_deg"], s["roll_deg"]) for s in shots])
f = hfov_to_f(tp["hfov_deg"])
gains = estimate_gains(lins, sats, Rs, f)
erp = render_erp(lins, clips, Rs, f, gains, W=2048, ss=cfg["supersample"], power=cfg["feather_power"],
                 kind=cfg["weight_kind"], gain_weight=cfg["gain_weight"], threads=cfg["threads"])
cv2.imwrite(a.out, np.clip(erp * cfg["output_scale"] + 0.5, 0, 255).astype(np.uint8))
print("wrote", a.out)
