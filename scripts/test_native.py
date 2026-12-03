"""C(native.c)와 numpy 함수에 같은 입력을 넣어 비교한다. usage: python scripts/test_native.py [반복 수]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src_fast"))
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import native, register as rg, stitch as st
from geom import *
LIB = native.LIB; assert LIB is not None, "build first"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
rng = np.random.default_rng(1); bad = 0


def both(fn, *a):
    native.LIB = LIB; c = fn(*a); native.LIB = None; p = fn(*a); native.LIB = LIB
    return c, p


def desc(n):
    d = rng.gamma(0.3, 1, (n, 128)).astype(np.float32); return np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7))


# 1 matching, including tiny sizes, sizes not divisible by 8, duplicates (ties)
k = 0
for t in range(N):
    n, m = rng.integers(0, 60, 2) if t % 3 else rng.integers(400, 1001, 2)
    a = desc(n); b = desc(m); q = min(n, m) // 2
    if q: b[:q] = a[:q] + rng.normal(0, 0.02, (q, 128)).astype(np.float32)
    if t % 5 == 0 and m > 4: b[1] = b[0]; b[3] = b[2]
    c, p = both(rg.match_desc, a, b); k += not np.array_equal(c, p)
print(f"match_desc: {N} cases, different {k}"); bad += k

# 2 RANSAC, 0..400 matches, also all wrong / all identical points
k = nd = tot = 0; dR = 0
for t in range(N):
    n = int(rng.integers(0, 12)) if t % 3 == 0 else int(rng.integers(6, 400)); f = hfov_to_f(rng.uniform(72, 77))
    R = expm(rng.normal(0, 0.4, 3)); x = rng.uniform([0, 0], [W_IMG, H_IMG], (n, 2)); d = pix_to_bearing(x, f) @ R.T; d[:, 2] = np.maximum(d[:, 2], 0.1)
    y = np.stack(bearing_to_pix(d, f), 1) + rng.normal(0, 0.6, (n, 2)); w = rng.random(n) < rng.uniform(0, 1); y[w] = rng.uniform([0, 0], [W_IMG, H_IMG], (int(w.sum()), 2))
    if t % 17 == 0 and n: x[:] = x[0]; y[:] = y[0]
    c, p = both(lambda j: rg.ransac_rotation_batch(j, iters=400), [(x, y, f, 2.5 / f)]); tot += n
    df = int((c[0][1] != p[0][1]).sum()); nd += df; k += df > 0
    if df == 0 and p[0][1].sum() >= 8: dR = max(dR, float(np.abs(c[0][0] - p[0][0]).max()))
print(f"ransac: {N} cases, different inlier sets {k} ({nd} of {tot} matches), max rotation difference {dR:.1e}"); big_r = k

# 3 bundle adjustment and 4 guided matching on synthetic photo sets
mr = mf = 0; kg = ng = tg = 0
for t in range(max(N // 10, 10)):
    n = 8; f = hfov_to_f(rng.uniform(72, 77)); Rt = np.array([pose_to_R(45 * i + rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-5, 5)) for i in range(n)])
    X = rng.normal(size=(6000, 3)); X[:, 1] *= 0.5; X /= np.linalg.norm(X, axis=1, keepdims=True); D = desc(6000); feats = []
    vis = []
    for i in range(n):
        c = X @ Rt[i]; z = np.maximum(c[:, 2], 1e-3); u = f * c[:, 0] / z + CX; v = -f * c[:, 1] / z + CY
        ok = np.flatnonzero((c[:, 2] > 0.2) & (u > -0.25) & (u < W_IMG - 1) & (v > -0.25) & (v < H_IMG - 1)); vis.append(ok)
        feats.append((np.stack([u[ok], v[ok]], 1) + rng.normal(0, 0.3, (len(ok), 2)), D[ok]))
    if t % 4 == 0: feats[3] = (np.zeros((0, 2)), np.zeros((0, 128), np.float32))
    R0 = expm(rng.normal(0, 0.001, (n, 3))) @ Rt
    for rad, sim in ((3.0, 0.75), (1.5, 0.7)):
        c, p = both(st.guided_matches, feats, R0, f, list(range(n)), rad, sim)
        sc = {(o[0], o[1], *a, *b) for o in c for a, b in zip(o[2], o[3])}; sp = {(o[0], o[1], *a, *b) for o in p for a, b in zip(o[2], o[3])}
        kg += 1; ng += len(sc ^ sp); tg += len(sp)
    (Rc, fc, ec), (Rp, fp, ep) = both(lambda: rg.bundle_adjust(R0, f * 1.01, p, fix=0, iters=30))
    mr = max(mr, max(rot_angle_deg(a @ b.T) for a, b in zip(Rc, Rp))); mf = max(mf, abs(fc - fp))
print(f"guided: {kg} cases, different matches {ng} of {tg}"); print(f"bundle: max rotation difference {mr:.1e} deg, focal {mf:.1e} px")
# 5 threads
a = [desc(700) for _ in range(12)]; jobs = [(i, j) for i in range(12) for j in range(12)]
with ThreadPoolExecutor(6) as ex: r1 = list(ex.map(lambda ij: rg.match_desc(a[ij[0]], a[ij[1]]), jobs))
k = sum(not np.array_equal(x, rg.match_desc(a[i], a[j])) for x, (i, j) in zip(r1, jobs)); print("threads: different", k); bad += k
print("RESULT", "ok" if bad == 0 and nd <= tot * 1e-3 and ng <= tg * 1e-3 and mr < 1e-3 else "CHECK")
sys.stdout.flush(); os._exit(0)
