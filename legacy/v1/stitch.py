"""24 perspective photos -> 2048x1024 ERP panorama (rotation-only stitching).

Pipeline
  1. undo vignetting, RootSIFT features
  2. pairwise matching + RANSAC homography (pure rotation => H = K R K^-1)
  3. rotation init (max spanning tree) + global bundle adjustment of 24 rotations and one shared focal
  4. leveling from the capture pattern (8 level / 7 up 45 / 7 down 45 / zenith / nadir)
  5. images that did not register are placed in empty pattern slots and refined photometrically
  6. per-image, per-channel gain compensation
  7. feather blending at 2x resolution, area downsample, hole fill
Usage: python stitch.py --images DIR --out out.png
"""
import argparse
import glob
import os
import time
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot

from common import capture_plan, pose_to_R, erp_dirs

W_IMG, H_IMG = 864, 648
CX, CY = (W_IMG - 1) / 2, (H_IMG - 1) / 2
LOG = []
CLIP = []
BLEND_POW = 0.5


def log(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    print(s, flush=True)


# ------------------------------------------------------------------ io / photometric
def vignette():
    xs, ys = np.meshgrid(np.linspace(-1, 1, W_IMG), np.linspace(-1, 1, H_IMG) * H_IMG / W_IMG)
    return (1.0 - 0.18 * (xs ** 2 + ys ** 2)).astype(np.float32)


def load(dirpath):
    paths = sorted(glob.glob(os.path.join(dirpath, "*.jpg")) + glob.glob(os.path.join(dirpath, "*.png")))
    vig = vignette()
    imgs = []
    CLIP.clear()
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        # saturated pixels carry no reliable value: remember them for weighting / gain estimation
        CLIP.append(cv2.dilate((im.max(2) >= 250).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32))
        imgs.append(im.astype(np.float32) / vig[..., None])
    return paths, imgs


# ------------------------------------------------------------------ features / matching
def features(imgs):
    sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.01, edgeThreshold=15)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    out = []
    for im in imgs:
        g = cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        g = clahe.apply(g)
        kp, des = sift.detectAndCompute(g, None)
        if des is None:
            out.append((np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)))
            continue
        des = des / (des.sum(1, keepdims=True) + 1e-7)
        des = np.sqrt(des).astype(np.float32)  # RootSIFT
        out.append((np.float32([k.pt for k in kp]), des))
    return out


def raw_matches(feats, ratio=0.9):
    """Mutual-ratio filtered putative matches for every pair: (pts_i, pts_j, ratio_value)."""
    n = len(feats)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw = {}
    for i in range(n):
        for j in range(i + 1, n):
            pi, di = feats[i]; pj, dj = feats[j]
            if len(di) < 8 or len(dj) < 8:
                continue
            m = bf.knnMatch(di, dj, k=2)
            g = [(a.queryIdx, a.trainIdx, a.distance / max(b.distance, 1e-9)) for a, b in (x for x in m if len(x) == 2)
                 if a.distance < ratio * b.distance]
            if len(g) < 6:
                continue
            g = np.array(g)
            raw[(i, j)] = (pi[g[:, 0].astype(int)], pj[g[:, 1].astype(int)], g[:, 2])
    return raw


def match_all(raw, ratio=0.8, min_inl=20):
    pairs = {}
    for (i, j), (a, b, r) in raw.items():
            sel = r < ratio
            if sel.sum() < min_inl:
                continue
            a = a[sel]; b = b[sel]
            H, inl = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 3.0, maxIters=5000, confidence=0.999)
            if H is None:
                continue
            inl = inl.ravel().astype(bool)
            if inl.sum() < min_inl:
                continue
            # reject degenerate H (rotation homographies are near-conjugate of a rotation)
            pairs[(i, j)] = (a[inl], b[inl])
    return pairs


# ------------------------------------------------------------------ geometry
def rays(pts, f):
    v = np.stack([(pts[:, 0] - CX) / f, -(pts[:, 1] - CY) / f, np.ones(len(pts))], -1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def kabsch(a, b):
    """R minimising |R a - b| (a, b: Nx3)."""
    Hm = a.T @ b
    U, S, Vt = np.linalg.svd(Hm)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def triad(a1, a2):
    t1 = a1
    t2 = np.cross(a1, a2); t2 /= np.linalg.norm(t2, axis=-1, keepdims=True) + 1e-12
    t3 = np.cross(t1, t2)
    return np.stack([t1, t2, t3], -1)  # columns


def rot_ransac(ra, rb, f, thr_px=2.5, iters=400, rng=None):
    """Rotation-only RANSAC: rb = R ra. Returns (R, inlier mask)."""
    rng = rng or np.random.default_rng(0)
    n = len(ra)
    if n < 4:
        return None, None
    i1 = rng.integers(0, n, iters); i2 = rng.integers(0, n, iters)
    ok = i1 != i2
    i1, i2 = i1[ok], i2[ok]
    Ta = triad(ra[i1], ra[i2]); Tb = triad(rb[i1], rb[i2])
    Rh = Tb @ np.transpose(Ta, (0, 2, 1))  # K,3,3
    pred = np.einsum("kij,nj->kni", Rh, ra)
    err = np.linalg.norm(pred - rb[None], axis=2) * f
    inl = err < thr_px
    cnt = inl.sum(1)
    k = int(np.argmax(cnt))
    m = inl[k]
    if m.sum() < 3:
        return None, None
    R = kabsch(ra[m], rb[m])
    m = np.linalg.norm((R @ ra.T).T - rb, axis=1) * f < thr_px
    if m.sum() >= 3:
        R = kabsch(ra[m], rb[m])
    return R, m


def init_rotations(n, pairs, f):
    # pair rotation R_ij: world-from-cam convention, R_j^T R_i maps cam-i rays to cam-j rays
    rel = {}
    for (i, j), (a, b) in pairs.items():
        rel[(i, j)] = kabsch(rays(a, f), rays(b, f))  # b_cam_j = Rel a_cam_i
    w = {k: len(v[0]) for k, v in pairs.items()}
    # max spanning tree (Prim) from the node with most inliers
    deg = np.zeros(n)
    for (i, j), c in w.items():
        deg[i] += c; deg[j] += c
    root = int(np.argmax(deg))
    R = {root: np.eye(3)}
    while True:
        best = None
        for (i, j), c in w.items():
            if (i in R) ^ (j in R):
                if best is None or c > best[0]:
                    best = (c, i, j)
        if best is None:
            break
        _, i, j = best
        Rel = rel[(i, j)]  # cam_j = Rel cam_i ; world = R_i cam_i = R_j cam_j -> R_j = R_i Rel^T
        if i in R:
            R[j] = R[i] @ Rel.T
        else:
            R[i] = R[j] @ Rel
    return R, root


def bundle_adjust(R, pairs, f0, fix, max_per_pair=150):
    ids = sorted(R)
    idx = {c: k for k, c in enumerate(ids)}
    obs = []
    rng = np.random.default_rng(0)
    for (i, j), (a, b) in pairs.items():
        if i not in idx or j not in idx:
            continue
        sel = rng.permutation(len(a))[:max_per_pair]
        for s in sel:
            obs.append((idx[i], idx[j], a[s, 0], a[s, 1], b[s, 0], b[s, 1]))
    obs = np.array(obs)
    ci, cj = obs[:, 0].astype(int), obs[:, 1].astype(int)
    n = len(ids)
    x0 = np.concatenate([np.concatenate([Rot.from_matrix(R[c]).as_rotvec() for c in ids]), [np.log(f0)]])

    def resid(x):
        rv = x[:-1].reshape(n, 3)
        f = np.exp(x[-1])
        Rm = Rot.from_rotvec(rv).as_matrix()
        Rm[idx[fix]] = R[fix]
        ra = rays(obs[:, 2:4], f); rb = rays(obs[:, 4:6], f)
        wa = np.einsum("nij,nj->ni", Rm[ci], ra)
        wb = np.einsum("nij,nj->ni", Rm[cj], rb)
        return ((wa - wb) * f).ravel()  # ~pixels

    m = len(obs)
    sp = lil_matrix((3 * m, 3 * n + 1), dtype=int)
    for k in range(3):
        rows = 3 * np.arange(m) + k
        for c in range(3):
            sp[rows, 3 * ci + c] = 1
            sp[rows, 3 * cj + c] = 1
    sp[:, -1] = 1
    r = least_squares(resid, x0, jac_sparsity=sp, loss="huber", f_scale=2.0, x_scale="jac",
                      max_nfev=200, method="trf")
    rv = r.x[:-1].reshape(n, 3)
    f = float(np.exp(r.x[-1]))
    out = {c: Rot.from_rotvec(rv[idx[c]]).as_matrix() for c in ids}
    out[fix] = R[fix]
    res = np.linalg.norm(resid(r.x).reshape(-1, 3), axis=1)
    return out, f, res, obs


# ------------------------------------------------------------------ leveling
NOM_PITCH = np.array([-90, -45, 0, 45, 90], float)


def level(R):
    """Return world rotation G so that G @ R_i is gravity-aligned."""
    Z = np.array([R[c][:, 2] for c in R])  # optical axes in world
    Y = np.array([R[c][:, 1] for c in R])  # image-up in world
    up = Y.sum(0); up /= np.linalg.norm(up)
    for _ in range(10):
        el = np.degrees(np.arcsin(np.clip(Z @ up, -1, 1)))
        nom = NOM_PITCH[np.argmin(np.abs(el[:, None] - NOM_PITCH[None]), 1)]
        # least squares: Z_i . u = sin(nom_i), plus image-up constraint for non-polar shots
        A = [Z]; bvec = [np.sin(np.radians(nom))]
        m = np.abs(nom) < 80
        # for a camera with pitch p and no roll, image-up . u = cos p
        A.append(Y[m]); bvec.append(np.cos(np.radians(nom[m])))
        A = np.vstack(A); bvec = np.concatenate(bvec)
        u = np.linalg.lstsq(A, bvec, rcond=None)[0]
        up = u / np.linalg.norm(u)
    # rotation taking up -> +y, then set yaw so the most-level horizon shot faces forward
    t = np.array([0, 1.0, 0])
    v = np.cross(up, t); s = np.linalg.norm(v); c = up @ t
    if s < 1e-9:
        G = np.eye(3)
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        G = np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)
    return G, nom


# ------------------------------------------------------------------ rendering
def cam_project(d_world, R, f):
    dc = d_world @ R  # world -> cam (R^T d)
    z = dc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = f * dc[..., 0] / z + CX
        v = -f * dc[..., 1] / z + CY
    ok = (z > 1e-6) & (u >= -0.5) & (u <= W_IMG - 0.5) & (v >= -0.5) & (v <= H_IMG - 0.5)
    return u.astype(np.float32), v.astype(np.float32), ok


WMODE = "linear"


def feather(u, v):
    du = np.clip(np.minimum(u + 0.5, W_IMG - 0.5 - u) / (W_IMG / 2), 0, 1)
    dv = np.clip(np.minimum(v + 0.5, H_IMG - 0.5 - v) / (H_IMG / 2), 0, 1)
    if WMODE == "cosine":  # 1 at centre, 0 at the border, smooth (raised cosine)
        return (0.5 - 0.5 * np.cos(np.pi * du)) * (0.5 - 0.5 * np.cos(np.pi * dv))
    return du * dv


def overlap_gains(imgs, R, f, ids, W=512):
    """Per-image per-channel gains from robust (median) log-ratios of overlapping, unclipped pixels."""
    d = erp_dirs(W, W // 2).astype(np.float32)
    samples, masks = {}, {}
    for c in ids:
        u, v, ok = cam_project(d, R[c], f)
        small = cv2.resize(imgs[c], (W_IMG // 2, H_IMG // 2), interpolation=cv2.INTER_AREA)
        clip = cv2.resize(CLIP[c], (W_IMG // 2, H_IMG // 2), interpolation=cv2.INTER_AREA) if CLIP else None
        s_ = cv2.remap(small, u / 2, v / 2, cv2.INTER_LINEAR)
        ok &= feather(u, v) > 0.03
        if clip is not None:
            ok &= cv2.remap(clip, u / 2, v / 2, cv2.INTER_LINEAR) < 0.01
        ok &= (s_.min(2) > 8)
        samples[c] = np.log(np.maximum(s_, 1)); masks[c] = ok
    n = len(ids); k = {c: i for i, c in enumerate(ids)}
    rows, rhs, wts = [], [], []
    for a_ in ids:
        for b_ in ids:
            if a_ >= b_:
                continue
            m = masks[a_] & masks[b_]
            N = int(m.sum())
            if N < 100:
                continue
            dlog = np.median(samples[b_][m] - samples[a_][m], axis=0)  # log g_a - log g_b
            rows.append((k[a_], k[b_])); rhs.append(dlog); wts.append(np.sqrt(N))
    G = np.zeros((n, 3))
    if rows:
        A = np.zeros((len(rows) + 1, n)); B = np.zeros((len(rows) + 1, 3))
        for r_, ((i, j), dl, w) in enumerate(zip(rows, rhs, wts)):
            A[r_, i] = w; A[r_, j] = -w; B[r_] = w * dl
        A[-1, :] = 1.0  # mean log gain = 0
        G = np.linalg.lstsq(A, B, rcond=None)[0]
    return {c: np.exp(G[k[c]]) for c in ids}


def render(imgs, R, f, ids, gains, W=2048, ss=2):
    Wr = W * ss
    d = erp_dirs(Wr, Wr // 2).astype(np.float32)
    acc = np.zeros((Wr // 2, Wr, 3), np.float32)
    wsum = np.zeros((Wr // 2, Wr), np.float32)
    for c in ids:
        u, v, ok = cam_project(d, R[c], f)
        w = feather(u, v) ** BLEND_POW * ok

        sel = w > 0
        if not sel.any():
            continue
        rows = np.nonzero(sel.any(1))[0]; cols = np.nonzero(sel.any(0))[0]
        y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        im = imgs[c] * gains[c][None, None, :].astype(np.float32)
        s = cv2.remap(im, u[y0:y1, x0:x1], v[y0:y1, x0:x1], cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REPLICATE)
        ww = w[y0:y1, x0:x1]
        if CLIP:
            cl = cv2.remap(CLIP[c], u[y0:y1, x0:x1], v[y0:y1, x0:x1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ww = ww * (1 - 0.99 * np.clip(cl, 0, 1))
        acc[y0:y1, x0:x1] += s * ww[..., None]
        wsum[y0:y1, x0:x1] += ww
    hole = wsum < 1e-6
    out = acc / np.maximum(wsum, 1e-6)[..., None]
    out = cv2.resize(out, (W, W // 2), interpolation=cv2.INTER_AREA)
    hole = cv2.resize(hole.astype(np.uint8), (W, W // 2), interpolation=cv2.INTER_NEAREST) > 0
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    if hole.any():
        # wrap-aware inpaint
        pad = 64
        ext = cv2.copyMakeBorder(out, 0, 0, pad, pad, cv2.BORDER_WRAP)
        hm = cv2.copyMakeBorder(hole.astype(np.uint8), 0, 0, pad, pad, cv2.BORDER_WRAP)
        small = cv2.resize(ext, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        hs = cv2.resize(hm, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
        fill = cv2.inpaint(small, hs, 5, cv2.INPAINT_TELEA)
        fill = cv2.resize(fill, (ext.shape[1], ext.shape[0]), interpolation=cv2.INTER_CUBIC)
        ext[hm > 0] = fill[hm > 0]
        out = ext[:, pad:-pad]
    return out, hole.mean()


# ------------------------------------------------------------------ capture-pattern slots
PLAN = capture_plan()


def slot_frame(R):
    """Yaw offset of the capture plan in the (levelled) frame and camera->slot assignment."""
    from scipy.optimize import linear_sum_assignment
    ids = sorted(R)
    Z = np.array([R[c][:, 2] for c in ids])
    best = None
    for off in np.arange(0, 360, 0.5):
        P = np.array([pose_to_R(y + off, p)[:, 2] for y, p in PLAN])
        ang = np.degrees(np.arccos(np.clip(Z @ P.T, -1, 1)))
        cost = np.minimum(ang, 25)
        r, c = linear_sum_assignment(cost)
        tot = cost[r, c].sum()
        if best is None or tot < best[0]:
            best = (tot, off, {ids[a]: int(b) for a, b in zip(r, c)}, ang[r, c])
    _, off, assign, angs = best
    # refine offset continuously
    return off, assign, dict(zip([ids[a] for a in range(len(ids))], angs))


def place_missing(imgs, R, f, missing, Wm=1024):
    from scipy.optimize import linear_sum_assignment, minimize
    off, assign, _ = slot_frame(R)
    used = set(assign[c] for c in R)
    free = [s for s in range(len(PLAN)) if s not in used]
    log(f"place_missing: yaw offset {off:.1f}, free slots {free}, missing {missing}")
    # small camera images (gray) and their pixel rays
    sc = 4
    w, h = W_IMG // sc, H_IMG // sc
    xs, ys = np.meshgrid(np.arange(w) * sc + (sc - 1) / 2, np.arange(h) * sc + (sc - 1) / 2)
    pts = np.stack([xs.ravel(), ys.ravel()], -1)
    cr = rays(pts, f)
    small = {c: cv2.cvtColor(cv2.resize(np.clip(imgs[c], 0, 255).astype(np.uint8), (w, h),
                                        interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
             for c in missing}

    def mosaic(Rd):
        g = {c: np.ones(3) for c in Rd}
        out, _ = render(imgs, Rd, f, sorted(Rd), g, W=Wm, ss=1)
        d = erp_dirs(Wm, Wm // 2).astype(np.float32)
        cov = np.zeros((Wm // 2, Wm), np.float32)
        for c in Rd:
            u, v, ok = cam_project(d, Rd[c], f)
            cov = np.maximum(cov, feather(u, v) * ok)
        g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return g, cov > 0.02

    from common import dirs_to_erp_uv

    def cost_for(c, Rm, base, cov):
        dw = cr @ Rm.T
        u, v = dirs_to_erp_uv(dw, Wm, Wm // 2)
        u = (u % Wm).reshape(h, w); v = v.reshape(h, w)
        b = cv2.remap(base, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).ravel()
        m = cv2.remap(cov.astype(np.float32), u, v, cv2.INTER_NEAREST).ravel() > 0.5
        if m.sum() < 300:
            return 2.0
        def ncc(x, y):
            x = x - x.mean(); y = y - y.mean()
            return (x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-6)
        n1 = ncc(small[c][m], b[m])
        # structure term: NCC of gradient magnitudes (robust to smooth lighting gradients)
        bi = b.reshape(h, w); ai = small[c].reshape(h, w)
        ga = np.hypot(cv2.Sobel(ai, cv2.CV_32F, 1, 0), cv2.Sobel(ai, cv2.CV_32F, 0, 1)).ravel()
        gb = np.hypot(cv2.Sobel(bi, cv2.CV_32F, 1, 0), cv2.Sobel(bi, cv2.CV_32F, 0, 1)).ravel()
        me = m & (cv2.erode(m.reshape(h, w).astype(np.uint8), np.ones((3, 3), np.uint8)).ravel() > 0)
        n2 = ncc(ga[me], gb[me]) if me.sum() > 200 else n1
        return float(1 - 0.5 * (n1 + n2))

    Rcur = dict(R)
    todo = list(missing)
    while todo:
        base, cov = mosaic(Rcur)
        C = np.full((len(todo), len(free)), 2.0); P = {}
        for a_, c in enumerate(todo):
            for b_, s in enumerate(free):
                py, pp = PLAN[s]
                cl = []
                polar = abs(pp) == 90
                yaws = np.arange(0, 360, 5) if polar else np.arange(-6, 6.1, 3)
                for dy in yaws:
                    for dp in ([0] if polar else np.arange(-6, 6.1, 3)):
                        for dr in ([0] if polar else np.arange(-4, 4.1, 4)):
                            Rm = pose_to_R(dy, pp, 0) if polar else pose_to_R(off + py + dy, pp + dp, dr)
                            cl.append((cost_for(c, Rm, base, cov), len(cl), Rm))
                cl.sort(key=lambda t: t[0])
                C[a_, b_] = cl[0][0]; P[(a_, b_)] = [t[2] for t in cl[:3]]
        r, cidx = linear_sum_assignment(C)
        # commit the most confident assignment, then recompute with the updated mosaic
        k = int(np.argmin(C[r, cidx]))
        a_, b_ = r[k], cidx[k]
        c, s = todo[a_], free[b_]
        obj = lambda x: cost_for(c, Rot.from_rotvec(x).as_matrix(), base, cov)
        best_r = None
        for R0 in P[(a_, b_)]:  # multi-start refinement from the 3 best coarse poses
            res = minimize(obj, Rot.from_rotvec(Rot.from_matrix(R0).as_rotvec()).as_rotvec(), method="Powell",
                           options={"xtol": 1e-4, "ftol": 1e-5, "maxfev": 400})
            if best_r is None or res.fun < best_r.fun:
                best_r = res
        res = best_r
        Rcur[c] = Rot.from_rotvec(res.x).as_matrix()
        log(f"  placed img {c} -> slot {s} cost {C[a_, b_]:.3f} -> {res.fun:.3f}")
        todo.remove(c); free.remove(s)
    return Rcur


# ------------------------------------------------------------------ main
def rel_angle(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def verify_pairs(raw, f, min_inl=12, thr=2.5, iters=500, min_raw=None):
    """Rotation-model RANSAC on every putative pair at focal f. Returns {pair: (a_inl, b_inl, Rrel)}."""
    rng = np.random.default_rng(0)
    out = {}
    for (i, j), (a, b, r) in raw.items():
        if min_raw and len(a) < min_raw:
            continue
        Rr, m = rot_ransac(rays(a, f), rays(b, f), f, thr_px=thr, iters=iters, rng=rng)
        if Rr is None or m.sum() < min_inl:
            continue
        if rel_angle(np.eye(3), Rr) > 110:  # plan neighbours are never that far apart
            continue
        pa = a[m]
        if np.linalg.det(np.cov(pa.T)) ** 0.25 < 12:  # inliers must be spread out
            continue
        out[(i, j)] = (pa, b[m], Rr)
    return out


def focal_search(raw):
    best = None
    for hf in np.arange(71.0, 78.01, 0.5):
        f = (W_IMG / 2) / np.tan(np.radians(hf) / 2)
        e = verify_pairs(raw, f, min_inl=15, thr=2.0, iters=300, min_raw=25)
        tot = sum(len(v[0]) for v in e.values())
        if best is None or tot > best[0]:
            best = (tot, f, hf)
    log(f"focal search: hfov {best[2]:.1f}")
    return best[1]


def cycle_filter(edges, tol=2.0):
    """Drop edges that are inconsistent in more triangles than they are consistent."""
    adj = {}
    for (i, j) in edges:
        adj.setdefault(i, set()).add(j); adj.setdefault(j, set()).add(i)

    def Rij(i, j):  # cam_j = Rij cam_i
        return edges[(i, j)][2] if (i, j) in edges else edges[(j, i)][2].T
    good, bad = {e: 0 for e in edges}, {e: 0 for e in edges}
    for (i, j) in edges:
        for k in adj[i] & adj[j]:
            E = Rij(j, k) @ Rij(i, j)  # i->k via j
            err = rel_angle(E, Rij(i, k))
            if err < tol:
                good[(i, j)] += 1
            else:
                bad[(i, j)] += 1
    keep = {e: v for e, v in edges.items() if not (bad[e] > good[e])}
    return keep, good


def register(raw, n, f):
    edges = verify_pairs(raw, f)
    nraw = len(edges)
    edges, good = cycle_filter(edges)
    log(f"edges {nraw} -> {len(edges)} after cycle filter")
    pairs = {k: (v[0], v[1]) for k, v in edges.items()}
    R = root = None
    for it in range(6):
        R, root = init_rotations(n, pairs, f)
        R, f, res, obs = bundle_adjust(R, pairs, f, root)
        errs = {}
        for (i, j), (pa, pb) in pairs.items():
            if i in R and j in R:
                wa = (R[i] @ rays(pa, f).T).T; wb = (R[j] @ rays(pb, f).T).T
                errs[(i, j)] = np.linalg.norm(wa - wb, axis=1) * f
        bad = [k for k, e in errs.items() if np.median(e) > 3]
        log(f"BA it{it}: hfov {2 * np.degrees(np.arctan(W_IMG / 2 / f)):.2f}, "
            f"median res {np.median(res):.2f}px, bad pairs {len(bad)}, reg {len(R)}/{n}")
        if not bad:
            for k, e in errs.items():
                pa, pb = pairs[k]
                pairs[k] = (pa[e < 3], pb[e < 3])
            break
        # drop only the worst third of the bad pairs, then re-solve
        bad.sort(key=lambda k: -np.median(errs[k]))
        for k in bad[:max(1, len(bad) // 3)]:
            del pairs[k]
    return R, f, pairs, root


def augment(raw, pairs, R, f, min_inl=10):
    """Add weaker pairs that agree with the current solution or attach unregistered cameras."""
    cand = verify_pairs(raw, f, min_inl=min_inl, thr=2.5, iters=800)
    added = 0
    for (i, j), (a, b, Rr) in cand.items():
        if (i, j) in pairs:
            continue
        if i in R and j in R:
            if rel_angle((R[j].T @ R[i]), Rr) > 1.5:
                continue
        pairs[(i, j)] = (a, b); added += 1
    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--poses", default=None, help="reuse poses from a _dbg.json (blend experiments)")
    ap.add_argument("--pow", type=float, default=0.5)
    ap.add_argument("--wmode", default="linear", choices=["linear", "cosine"])
    a = ap.parse_args()
    global BLEND_POW, WMODE
    BLEND_POW = a.pow
    WMODE = a.wmode
    t0 = time.time()
    paths, imgs = load(a.images)
    n = len(imgs)
    if a.poses:
        import json
        dbg = json.load(open(a.poses))
        names = [os.path.basename(p) for p in paths]
        R = {names.index(k): np.array(v) for k, v in dbg["poses"].items()}
        f = dbg["f"]
        gains = overlap_gains(imgs, R, f, sorted(R))
        out, hole = render(imgs, R, f, sorted(R), gains)
        cv2.imwrite(a.out, out)
        log(f"rendered from poses {time.time() - t0:.1f}s")
        return
    feats = features(imgs)
    raw = raw_matches(feats)
    log(f"features+matching {time.time() - t0:.1f}s")
    f0 = focal_search(raw)
    R, f, pairs, root = register(raw, n, f0)
    # stage B: rotation-model verification of weak pairs
    added = augment(raw, pairs, R, f)
    R2, root2 = init_rotations(n, pairs, f)
    R2, f2, res, _ = bundle_adjust(R2, pairs, f, root2)
    log(f"augment: +{added} pairs, reg {len(R2)}/{n}, median res {np.median(res):.2f}px")
    if len(R2) >= len(R) and np.median(res) < 1.5:
        R, f = R2, f2
    G, nom = level(R)
    R = {c: G @ R[c] for c in R}
    # sanity: drop registered cameras that sit far from any plan slot
    off, assign, angs = slot_frame(R)
    far = [c for c in R if angs[c] > 14]
    for c in far:
        del R[c]
    if far:
        log(f"dropped off-pattern cameras {far}")
    missing = [c for c in range(n) if c not in R]
    if missing:
        R = place_missing(imgs, R, f, missing)
        G2, _ = level(R)
        R = {c: G2 @ R[c] for c in R}
    gains = overlap_gains(imgs, R, f, sorted(R))
    out, hole = render(imgs, R, f, sorted(R), gains)
    cv2.imwrite(a.out, out)
    log(f"done {time.time() - t0:.1f}s, holes {hole * 100:.2f}%")
    if a.debug:
        import json
        dbg = {"f": f, "hfov": 2 * np.degrees(np.arctan(W_IMG / 2 / f)),
               "missing": [os.path.basename(paths[c]) for c in missing],
               "poses": {os.path.basename(paths[c]): R[c].tolist() for c in R}, "log": LOG}
        json.dump(dbg, open(os.path.splitext(a.out)[0] + "_dbg.json", "w"), indent=1)


if __name__ == "__main__":
    main()
