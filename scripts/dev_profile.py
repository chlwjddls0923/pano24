"""진단용: 단계별 시간을 따로 잰다 (Jetson에서 실행).

usage: python scripts/dev_profile.py IMAGES_DIR
  SIFT(특징점 수별), 비네팅 보정, 직접 정렬 피라미드, PNG 저장(압축 강도별) 시간을 출력한다.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "legacy", "src_cpu"))
import cv2                      # noqa: E402
import numpy as np              # noqa: E402
from concurrent.futures import ThreadPoolExecutor   # noqa: E402
from register import extract_sift                   # noqa: E402
from render import prep_photo                       # noqa: E402
import dense as dn                                  # noqa: E402

d = sys.argv[1]
names = sorted(n for n in os.listdir(d) if n.endswith(".jpg"))
t = time.perf_counter(); imgs = [cv2.imread(os.path.join(d, n)) for n in names]
print(f"read 24 jpg            {time.perf_counter() - t:6.2f}s")
t = time.perf_counter(); prep = [prep_photo(im) for im in imgs]
print(f"prep_photo (devignette) {time.perf_counter() - t:6.2f}s")
grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs]
for nmax in (4000, 2500, 1500):
    with ThreadPoolExecutor(6) as ex:
        t = time.perf_counter(); feats = list(ex.map(lambda g: extract_sift(g, 0.012, nmax), grays))
    print(f"SIFT nmax {nmax:5d} (6 thr) {time.perf_counter() - t:6.2f}s  median kp {int(np.median([len(f[0]) for f in feats]))}")
t = time.perf_counter(); pyr = dn.Pyramid([p[0] for p in prep], [p[1] for p in prep])
print(f"dense Pyramid build    {time.perf_counter() - t:6.2f}s")
out = np.random.default_rng(0).integers(0, 256, (1024, 2048, 3), dtype=np.uint8)
out = cv2.GaussianBlur(out, (0, 0), 3)          # image-like smoothness
for lvl in (1, 3, 0):
    p = f"/tmp/_prof_{lvl}.png"
    t = time.perf_counter(); cv2.imwrite(p, out, [cv2.IMWRITE_PNG_COMPRESSION, lvl])
    print(f"PNG write level {lvl}      {time.perf_counter() - t:6.2f}s  {os.path.getsize(p) / 1e6:.1f} MB")
    os.remove(p)
