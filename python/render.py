"""Warping photos onto the sphere (ERP), photometric calibration and blending."""
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
from blas_threads import threadpool_limits
import native
from native import ptr
import threading
from geom import *

_DIRS = {}


def dirs_cached(W, H):
    if (W, H) not in _DIRS:
        _DIRS[(W, H)] = erp_dirs(W, H).astype(np.float32)
    return _DIRS[(W, H)]


_FP = {}


def _footprint_rays(f):
    """Camera rays of a 40 x 30 grid over the photo (the same for every photo of a set: kept per focal length)."""
    f = float(f)
    rays = _FP.get(f)
    if rays is None:                            # several threads may get here at once: each returns its own result
        xs = np.linspace(0, W_IMG - 1, 40); ys = np.linspace(0, H_IMG - 1, 30)
        gx, gy = np.meshgrid(xs, ys)
        rays = pix_to_bearing(np.stack([gx.ravel(), gy.ravel()], 1), f)
        if len(_FP) > 16:
            _FP.clear()
        _FP[f] = rays
    return rays


def footprint_rows(R, f, H, margin_deg=2.0):
    """Row range of the ERP (height H) touched by a photo with rotation R."""
    d = _footprint_rays(f) @ R.T
    lat = np.degrees(np.arcsin(np.clip(d[:, 1], -1, 1)))
    lo, hi = lat.min() - margin_deg, lat.max() + margin_deg
    # a photo that contains a pole reaches +-90
    if (R[:, 2] @ np.array([0, 1.0, 0])) > 0 and _contains_dir(R, f, np.array([0, 1.0, 0])):
        hi = 90.0
    if _contains_dir(R, f, np.array([0, -1.0, 0])):
        lo = -90.0
    v0 = int(np.floor((0.5 - min(hi, 90.0) / 180.0) * H)); v1 = int(np.ceil((0.5 - max(lo, -90.0) / 180.0) * H))
    return max(v0, 0), min(v1, H)


def footprint_cols(R, f, W, margin_deg=2.0):
    """Column intervals [(c0, c1), ...] of an ERP of width W touched by a photo with rotation R.
    The whole width if the photo contains a pole."""
    if _contains_dir(R, f, np.array([0, 1.0, 0])) or _contains_dir(R, f, np.array([0, -1.0, 0])):
        return [(0, W)]
    d = _footprint_rays(f) @ R.T
    lon = np.degrees(np.arctan2(d[:, 0], d[:, 2]))
    # smallest arc containing all longitudes: centre on the optical axis
    c = np.degrees(np.arctan2(R[0, 2], R[2, 2]))
    rel = (lon - c + 180.0) % 360.0 - 180.0
    lo, hi = c + rel.min() - margin_deg, c + rel.max() + margin_deg
    if hi - lo >= 359.0:
        return [(0, W)]
    to_col = lambda a: (a / 360.0 + 0.5) * W
    a0, a1 = to_col(lo), to_col(hi)
    out = []
    for off in (-W, 0, W):                     # split at the wrap
        b0, b1 = max(int(np.floor(a0 + off)), 0), min(int(np.ceil(a1 + off)), W)
        if b1 > b0:
            out.append((b0, b1))
    return out


def _contains_dir(R, f, d):
    c = R.T @ d
    if c[2] <= 1e-6:
        return False
    x = f * c[0] / c[2] + CX; y = -f * c[1] / c[2] + CY
    return (-1 <= x <= W_IMG) and (-1 <= y <= H_IMG)


def project_rows(R, f, W, H, v0, v1, c0=0, c1=None):
    """Photo pixel coordinates (x, y) for ERP rows v0:v1 (columns c0:c1); inside = lands on the photo."""
    c1 = W if c1 is None else c1
    d = dirs_cached(W, H)[v0:v1, c0:c1].reshape(-1, 3)
    c = d @ R.astype(np.float32)                 # R^T d
    z = c[:, 2]
    ok = z > 0.05
    zs = np.where(ok, z, 1.0)
    x = (f * c[:, 0] / zs + CX).astype(np.float32)
    y = (-f * c[:, 1] / zs + CY).astype(np.float32)
    inside = ok & (x >= 0) & (x <= W_IMG - 1) & (y >= 0) & (y <= H_IMG - 1)
    shp = (v1 - v0, c1 - c0)
    return x.reshape(shp), y.reshape(shp), inside.reshape(shp)


VIG = vignette_map()
CLIP_LEVEL = 254          # a channel at or above this value is treated as clipped (255 before JPEG)
CLIP_DILATE = 3           # the clip mask is grown by this kernel size (JPEG ringing next to clipped areas)


def weight_map(x, y, kind="linear", power=1.0, f=None):
    """Blend weight of a photo pixel: 1 at the centre, 0 at the border.
    'cosine' is the cos(u*pi/2)*cos(v*pi/2) window (as in lite360GS generate_cosine_weight).
    'ivar' multiplies the cosine window by the inverse noise variance of the corrected pixel
    (vignetting gain squared) times the sampling density of the pinhole image on the sphere."""
    u = np.clip(np.abs(2.0 * x / (W_IMG - 1) - 1.0), 0, 1)
    v = np.clip(np.abs(2.0 * y / (H_IMG - 1) - 1.0), 0, 1)
    if kind in ("cosine", "ivar"):
        w = np.cos(u * (np.pi / 2)) * np.cos(v * (np.pi / 2))
    else:
        w = (1.0 - u) * (1.0 - v)
    w = np.maximum(w, 0.0)
    if power != 1.0:
        w = w ** power
    if kind == "ivar":
        rho2 = u * u + (v * (H_IMG / W_IMG)) ** 2
        vig = 1.0 - 0.18 * rho2
        dens = (1.0 + rho2 * ((W_IMG - 1) / 2.0 / f) ** 2) ** 1.5
        w = w * vig * vig * dens
    return w


def clip_mask(img_u8):
    """Per-channel mask (float32) of the clipped values of a photo, grown by CLIP_DILATE."""
    clip = (img_u8 >= CLIP_LEVEL).astype(np.uint8)
    if CLIP_DILATE > 1:
        clip = cv2.dilate(clip, np.ones((CLIP_DILATE, CLIP_DILATE), np.uint8))
    return clip.astype(np.float32)


def prep_photo(img_u8):
    """uint8 BGR photo -> (devignetted float32 image, per-pixel 'unreliable' mask, per-channel clip mask)."""
    sat = (img_u8.max(2) >= 250)
    lin = img_u8.astype(np.float32) / VIG[..., None]
    return lin, sat, clip_mask(img_u8)


def prep_all(img_u8):
    """prep_photo and gain_inputs of one photo: (lin, sat, clip, (small, bad)).  With the C library the per-pixel
    parts are one pass (same values) and clip is None: only the CPU render reads it, see LazyClips."""
    if native.LIB is not None and img_u8.dtype == np.uint8 and img_u8.shape == (H_IMG, W_IMG, 3) and VIG.shape == (H_IMG, W_IMG):
        im = np.ascontiguousarray(img_u8)
        lin = np.empty((H_IMG, W_IMG, 3), np.float32); sat = np.empty((H_IMG, W_IMG), np.uint8); dark = np.empty((H_IMG, W_IMG), np.uint8)
        native.LIB.prep_photo(ptr(im), ptr(VIG), ptr(lin), ptr(sat), ptr(dark), H_IMG * W_IMG)
        small = cv2.GaussianBlur(lin, (0, 0), 1.5)
        bad = cv2.dilate(sat, np.ones((5, 5), np.uint8))
        return lin, sat.view(np.bool_), None, (small, np.maximum(bad, dark).astype(np.float32))
    lin, sat, clip = prep_photo(img_u8)
    return lin, sat, clip, gain_inputs(lin, sat)


class LazyClips:
    """clips[i] for render_erp: the masks that prep_all left out are made when (if) they are read."""
    def __init__(self, imgs, clips):
        self.imgs = imgs; self.clips = list(clips)

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        if self.clips[i] is None:
            self.clips[i] = clip_mask(self.imgs[i])
        return self.clips[i]


_WTAB = {}
_WLOCK = threading.Lock()


def weight_table(kind, power, f):
    """Blend weight of every photo pixel (it only depends on the position inside the photo).  Cached, so it
    can be computed in the background as soon as the focal length is final."""
    key = (kind, float(power), float(f))
    with _WLOCK:
        if key not in _WTAB:
            gy, gx = np.mgrid[0:H_IMG, 0:W_IMG].astype(np.float32)
            _WTAB.clear()
            _WTAB[key] = np.maximum(weight_map(gx, gy, kind, power, f), 0).astype(np.float32)
        return _WTAB[key]


def gain_inputs(lin, sat):
    """The pose-independent inputs of estimate_gains for one photo: smoothed photo and 'do not use' mask."""
    small = cv2.GaussianBlur(lin, (0, 0), 1.5)
    bad = cv2.dilate(sat.astype(np.uint8), np.ones((5, 5), np.uint8))
    dark = (lin.max(2) < 12).astype(np.uint8)
    return small, np.maximum(bad, dark).astype(np.float32)


GAINS_NATIVE = True


def _gain_sums_native(Rs, f, idx, W, H, pre, coslat, threads):
    """The layers and pair sums of estimate_gains in one C call (native.c gain_sums).  None: use the numpy code."""
    m = len(idx)
    if m < 2:
        return []
    box = np.empty((m, 4), np.int32)
    for a, i in enumerate(idx):
        v0, v1 = footprint_rows(Rs[i], f, H)
        cs = footprint_cols(Rs[i], f, W)
        box[a] = (v0, v1) + (cs[0] if len(cs) == 1 else (0, W))
    keep = [(np.ascontiguousarray(pre[i][0], np.float32), np.ascontiguousarray(pre[i][1], np.float32)) for i in idx]
    if any(s.shape != (H_IMG, W_IMG, 3) or b.shape != (H_IMG, W_IMG) for s, b in keep):
        return None
    small = np.array([s.ctypes.data for s, _ in keep], np.uint64); bad = np.array([b.ctypes.data for _, b in keep], np.uint64)
    R32 = np.ascontiguousarray(np.stack([np.asarray(Rs[i]) for i in idx]).astype(np.float32).reshape(m, 9))
    dirs = np.ascontiguousarray(dirs_cached(W, H), np.float32); cl = np.ascontiguousarray(coslat.ravel(), np.float32)
    npair = m * (m - 1) // 2
    wsum = np.empty(npair); si = np.empty((npair, 3)); sj = np.empty((npair, 3))
    if native.LIB.gain_sums(m, ptr(R32), float(f), ptr(small), ptr(bad), ptr(box), ptr(dirs), ptr(cl), W, H, ptr(wsum), ptr(si), ptr(sj), int(threads)):
        return None
    return [None if w < 0 else (float(w), si[p], sj[p]) for p, w in enumerate(wsum)]


def estimate_gains(lins, sats, Rs, f, idx=None, W=1024, lam=1e-3, threads=6, pre=None):
    """Per-photo, per-channel gains from the overlap regions.  For every overlapping pair the ratio of the
    summed intensities gives log g_i - log g_j; all pairs are solved together by weighted least squares
    with the anchor 'mean log gain = 0' (same idea as lite360GS global_align_depth_scales_4walls).
    Returns g (n,3) such that lin_i / g_i is consistent across photos."""
    n = len(lins)
    idx = list(range(n)) if idx is None else list(idx)
    H = W // 2
    layers = {}
    coslat = np.cos(np.radians(90 - (np.arange(H) + 0.5) * 180 / H)).astype(np.float32)[:, None]
    def layer(i):
        v0, v1 = footprint_rows(Rs[i], f, H)
        cs = footprint_cols(Rs[i], f, W)        # only the columns the photo reaches (all of them at a pole / the seam)
        c0, c1 = cs[0] if len(cs) == 1 else (0, W)
        x, y, inside = project_rows(Rs[i], f, W, H, v0, v1, c0, c1)
        small, badf = pre[i] if pre is not None else gain_inputs(lins[i], sats[i])
        col = cv2.remap(small, x, y, cv2.INTER_LINEAR)
        b = cv2.remap(badf, x, y, cv2.INTER_LINEAR)
        m = inside & (b < 0.01) & (x > 3) & (x < W_IMG - 4) & (y > 3) & (y < H_IMG - 4)
        return (v0, v1, col, m, c0, c1)
    dirs_cached(W, H)                           # fill the cache before the threads start

    def pair(ij):
        i, j = ij
        v0 = max(layers[i][0], layers[j][0]); v1 = min(layers[i][1], layers[j][1])
        c0 = max(layers[i][4], layers[j][4]); c1 = min(layers[i][5], layers[j][5])
        if v1 - v0 < 4 or c1 <= c0:
            return None
        cut = lambda L, a: a[v0 - L[0]:v1 - L[0], c0 - L[4]:c1 - L[4]]
        ci = cut(layers[i], layers[i][2]); mi = cut(layers[i], layers[i][3])
        cj = cut(layers[j], layers[j][2]); mj = cut(layers[j], layers[j][3])
        m = mi & mj
        wsum = float((m * coslat[v0:v1]).sum())
        if wsum < 150:
            return None
        wm = (m * coslat[v0:v1])[..., None]
        return wsum, (ci * wm).sum((0, 1)), (cj * wm).sum((0, 1))
    pairs = [(idx[a], idx[b_]) for a in range(len(idx)) for b_ in range(a + 1, len(idx))]
    sums = _gain_sums_native(Rs, f, idx, W, H, pre, coslat, threads) if (GAINS_NATIVE and native.LIB is not None and pre is not None and W_IMG == 864 and H_IMG == 648) else None
    if sums is None:
        with threadpool_limits(1, user_api="blas"):
            with ThreadPoolExecutor(threads) as ex:
                layers = dict(zip(idx, ex.map(layer, idx)))
                sums = list(ex.map(pair, pairs))     # pairs are independent; collected in the original order
    A = []; rhs = [[], [], []]; wts = []
    for (i, j), r in zip(pairs, sums):
        if r is None:
            continue
        wsum, si, sj = r
        row = np.zeros(n); row[i] = 1; row[j] = -1
        A.append(row); wts.append(wsum)
        for c in range(3):
            rhs[c].append(np.log(si[c] / sj[c]))
    g = np.ones((n, 3))
    if not A:
        return g
    A = np.array(A); wts = np.sqrt(np.array(wts))
    Aw = A * wts[:, None]
    used = np.zeros(n, bool); used[idx] = True
    for c in range(3):
        bw = np.array(rhs[c]) * wts
        M = Aw.T @ Aw + lam * np.eye(n) * (wts ** 2).mean()
        x = np.linalg.solve(M, Aw.T @ bw)
        x[used] -= x[used].mean()
        g[:, c] = np.exp(x)
    return g


FILL_NATIVE = True


def fill_pushpull(val, wgt, thr=0.5, fill_only=False):
    """Smoothly fill pixels with wgt < thr from their surroundings (pyramid push-pull). Horizontal wrap.
    fill_only: the caller reads the result only where wgt == 0; there the finest level is just the
    up-sampled coarser level (alpha = 0), so its blend is skipped (same values at those pixels)."""
    H, W = val.shape
    if fill_only and FILL_NATIVE and native.LIB is not None:
        v = np.ascontiguousarray(val, np.float32); g = np.ascontiguousarray(wgt, np.float32); o = np.empty((H, W), np.float32)
        if not native.LIB.pushpull_fill(ptr(v), ptr(g), H, W, float(thr), ptr(o)):
            return o
    pad = W // 4
    v = np.concatenate([val[:, -pad:], val, val[:, :pad]], 1)
    w = np.concatenate([wgt[:, -pad:], wgt, wgt[:, :pad]], 1)
    levels = [(v * w, w)]
    while min(levels[-1][0].shape) > 8:
        a, b = levels[-1]
        sz = ((a.shape[1] + 1) // 2, (a.shape[0] + 1) // 2)
        levels.append((cv2.resize(a, sz, interpolation=cv2.INTER_AREA), cv2.resize(b, sz, interpolation=cv2.INTER_AREA)))
    a, b = levels[-1]
    cur = a / np.maximum(b, 1e-6)
    if (b <= 1e-6).any():
        cur[b <= 1e-6] = a.sum() / max(b.sum(), 1e-6)
    for li in range(len(levels) - 2, -1, -1):
        a, b = levels[li]
        up = cv2.resize(cur, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
        if fill_only and li == 0:
            cur = up
            break
        alpha = np.clip(b / thr, 0, 1)
        cur = alpha * (a / np.maximum(b, 1e-6)) + (1 - alpha) * up
    return cur[:, pad:pad + W].astype(np.float32)


def _percentile_known(x, known, q):
    """np.percentile(x[known], q) for a float32 image: the two neighbouring order statistics come from a counting
    selection in C (no copy of the known values, no partition), the interpolation is numpy's own single-precision
    formula (checked against np.percentile on thousands of arrays).  Anything unusual: numpy itself."""
    if native.LIB is not None and x.dtype == np.float32 and x.flags.c_contiguous and known.flags.c_contiguous:
        cnt = int(np.count_nonzero(known))
        if cnt >= 2:
            vi = np.float32((cnt - 1) * np.true_divide(q, np.float32(100)))
            k = int(np.floor(vi)); t = np.float32(vi - np.floor(vi))
            lo = np.zeros(1, np.float32); hi = np.zeros(1, np.float32)
            if native.LIB.kth_pair(ptr(x), ptr(known.view(np.uint8)), x.size, min(k, cnt - 2), ptr(lo), ptr(hi)) == cnt:
                if k + 1 >= cnt:
                    return np.float32(hi[0])
                d = np.float32(hi[0] - lo[0])
                return np.float32(hi[0] - d * (np.float32(1) - t)) if t >= 0.5 else np.float32(lo[0] + d * t)
    return np.percentile(x[known], q)


def finish(num_f, den_f, lb_f, cov_f, stats=None, threads=6, pre=None):
    """Weighted sums -> image, and filling of the pixels where every photo is clipped.
    1) pixels where only some channels are clipped keep the colour of the surroundings: the channel ratio
       (smooth even where brightness is not) is filled and multiplied by a measured channel;
    2) whatever is still unknown is filled smoothly from fully known pixels (same support for all channels,
       so no colour cast).  Both are kept above the lower bound given by the clipped photos.
    Same arithmetic as the original full-frame code, but the per-pixel steps only touch the pixels to fill
    and the independent fills run in threads."""
    if pre is not None:                         # the GPU kernel has already done the division (same single-precision steps)
        out, known = pre
        H, W = out.shape[:2]
    else:
        H, W = den_f.shape[:2]
        known = np.empty((H, W, 3), bool); out = np.empty((H, W, 3), np.float32)

    def div(r0):
        r1 = min(r0 + 128, H)
        k = den_f[r0:r1] > 1e-5
        known[r0:r1] = k
        out[r0:r1] = np.where(k, num_f[r0:r1] / np.maximum(den_f[r0:r1], 1e-9), 0)
    with ThreadPoolExecutor(threads) as ex:
        if pre is None:
            list(ex.map(div, range(0, H, 128)))
        n_fill = known.size - int(np.count_nonzero(known))
        if n_fill:
            kc = list(ex.map(lambda c: np.ascontiguousarray(known[..., c]), range(3)))
            oc = list(ex.map(lambda c: np.ascontiguousarray(out[..., c]), range(3)))
            white = list(ex.map(lambda c: _percentile_known(oc[c], kc[c], 99.95) if kc[c].any() else 255.0, range(3)))
            idx = [np.flatnonzero(~kc[c]) for c in range(3)]         # per channel: pixels to fill
            lbv = [lb_f.reshape(-1, 3)[idx[c], c] for c in range(3)]
            hiv = [np.maximum(white[c], lbv[c]) for c in range(3)]
            flat = out.reshape(-1, 3)
            pairs = [(c, k) for c in range(3) for k in range(3) if k != c]

            def ratio_fill(ck):
                c, k = ck
                m = kc[k].ravel()[idx[c]]                             # channel c unknown, channel k measured
                if not m.any():
                    return None
                if FILL_NATIVE and native.LIB is not None and H % 2 == 0 and W % 8 == 0:
                    # the same mask, ratio and fill in C, without the full-size intermediate arrays
                    kn = kc[c].view(np.uint8); kd = kc[k].view(np.uint8); num = oc[c]; den = oc[k]
                    thr = float(0.85 * white[k])
                    if native.LIB.ratio_count(ptr(den), ptr(kn), ptr(kd), H * W, thr) < 500:
                        thr = 8.0
                        if native.LIB.ratio_count(ptr(den), ptr(kn), ptr(kd), H * W, thr) < 100:
                            return None
                    rf = np.empty((H, W), np.float32)
                    if not native.LIB.ratio_fill(ptr(num), ptr(den), ptr(kn), ptr(kd), H, W, thr, 0.5, ptr(rf)):
                        ii = idx[c][m]
                        return m, oc[k].ravel()[ii] * rf.ravel()[ii]
                kk = kc[c] & kc[k]
                # clipped pixels are bright: take the colour ratio from other bright pixels only
                both = kk & (oc[k] > 0.85 * white[k])
                if both.sum() < 500:
                    both = kk & (oc[k] > 8)
                if both.sum() < 100:
                    return None
                ratio = np.where(both, oc[c] / np.maximum(oc[k], 1e-3), 0).astype(np.float32)
                rf = fill_pushpull(ratio, both.astype(np.float32), fill_only=True)
                ii = idx[c][m]
                return m, oc[k].ravel()[ii] * rf.ravel()[ii]
            res = dict(zip(pairs, ex.map(ratio_fill, pairs)))
            kn = [k_.copy() for k_ in kc]
            rest = []
            for c in range(3):
                acc = np.zeros(len(idx[c]), np.float32); cnt = np.zeros(len(idx[c]), np.float32)
                for k in range(3):
                    if k != c and res[(c, k)] is not None:
                        m, v = res[(c, k)]
                        acc[m] += v; cnt[m] += 1
                g = cnt > 0
                if g.any():
                    v = np.clip(acc[g] / cnt[g], lbv[c][g], hiv[c][g])
                    oc[c].ravel()[idx[c][g]] = v; flat[idx[c][g], c] = v
                    kn[c].ravel()[idx[c][g]] = True
                rest.append(~g)
            if any(r.any() for r in rest):
                full = (kn[0] & kn[1] & kn[2]).astype(np.float32)

                def smooth_fill(c):
                    if not rest[c].any():
                        return
                    pp = fill_pushpull(oc[c] * full, full, fill_only=True)
                    ii = idx[c][rest[c]]
                    flat[ii, c] = np.clip(pp.ravel()[ii], lbv[c][rest[c]], hiv[c][rest[c]])
                list(ex.map(smooth_fill, range(3)))
    if stats is not None:
        if stats.get("debug"):
            stats["known"] = known; stats["lb"] = lb_f
        stats["filled_fraction"] = n_fill / (3.0 * H * W)
        stats["uncovered_fraction"] = float((cov_f == 0).mean())
    return out


def render_erp(lins, clips, Rs, f, gains, idx=None, W=2048, ss=3, power=1.0, kind="linear",
               interp=cv2.INTER_CUBIC, strip=32, stats=None, gain_weight=False, threads=1):
    """Blend the photos into an ERP of width W.  Rendered at ss x resolution in horizontal strips and
    box-filtered down (the ground truth is a 3x3 box average of its source).  Clipped channels are left
    out of the average; where every photo is clipped the value is filled from the surroundings and kept
    above the lower bound that the clipped photos give."""
    n = len(lins)
    idx = list(range(n)) if idx is None else list(idx)
    H = W // 2
    Wb, Hb = W * ss, H * ss
    imgs = {i: lins[i] / gains[i][None, None, :].astype(np.float32) for i in idx}
    rows = {i: footprint_rows(Rs[i], f, Hb) for i in idx}
    colsets = {i: footprint_cols(Rs[i], f, Wb) for i in idx}
    num_f = np.zeros((H, W, 3), np.float32); den_f = np.zeros((H, W, 3), np.float32)
    lb_f = np.zeros((H, W, 3), np.float32); cov_f = np.zeros((H, W), np.float32)
    # the blend weight only depends on the position inside the photo: tabulate it once, then sample it
    wtab = weight_table(kind, power, f)
    lon = ((np.arange(Wb) + 0.5) / Wb - 0.5) * 2 * np.pi
    sl, cl = np.sin(lon).astype(np.float32), np.cos(lon).astype(np.float32)
    def do_strip(r0):                      # strips are independent -> one thread each
        r1 = min(r0 + strip, H)
        v0, v1 = r0 * ss, r1 * ss
        lat = (0.5 - (np.arange(v0, v1) + 0.5) / Hb) * np.pi
        cla, sla = np.cos(lat).astype(np.float32)[:, None], np.sin(lat).astype(np.float32)[:, None]
        num = np.zeros((v1 - v0, Wb, 3), np.float32); den = np.zeros((v1 - v0, Wb, 3), np.float32)
        lb = np.zeros((v1 - v0, Wb, 3), np.float32); cov = np.zeros((v1 - v0, Wb), np.float32)
        any_clip = False
        for i in idx:
            if rows[i][1] <= v0 or rows[i][0] >= v1:
                continue
            for (c0, c1) in colsets[i]:
                nc = c1 - c0
                d = np.stack([cla * sl[None, c0:c1], np.broadcast_to(sla, (v1 - v0, nc)), cla * cl[None, c0:c1]], -1).reshape(-1, 3)
                c = d @ Rs[i].astype(np.float32)
                z = c[:, 2]
                ok = z > 0.05
                zs = np.where(ok, z, 1.0)
                xs_ = (f * c[:, 0] / zs + CX).astype(np.float32).reshape(v1 - v0, nc)
                ys_ = (-f * c[:, 1] / zs + CY).astype(np.float32).reshape(v1 - v0, nc)
                ins = ok.reshape(v1 - v0, nc) & (xs_ >= 0) & (xs_ <= W_IMG - 1) & (ys_ >= 0) & (ys_ <= H_IMG - 1)
                if not ins.any():
                    continue
                col = cv2.remap(imgs[i], xs_, ys_, interp, borderMode=cv2.BORDER_REFLECT)
                cm = cv2.remap(clips[i], xs_, ys_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                w = np.maximum(cv2.remap(wtab, xs_, ys_, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), 1e-4) * ins
                if gain_weight:                      # noise of a corrected photo is ~ 1/gain
                    w = w * float(np.mean(gains[i])) ** 2
                wv = w[..., None] * (cm < 0.01)
                num[:, c0:c1] += col * wv; den[:, c0:c1] += wv
                clipped = (cm > 0.5) & ins[..., None]
                if clipped.any():
                    any_clip = True
                    lb[:, c0:c1] = np.maximum(lb[:, c0:c1], np.where(clipped, col, 0))
                cov[:, c0:c1] += ins
        shp = (r1 - r0, ss, W, ss)
        box = lambda a: cv2.resize(a, (W, r1 - r0), interpolation=cv2.INTER_AREA) * float(ss * ss)   # ss x ss block sums
        num_f[r0:r1] = box(num); den_f[r0:r1] = box(den); cov_f[r0:r1] = box(cov)
        if any_clip:
            lb_f[r0:r1] = lb.reshape(shp + (3,)).max((1, 3))
    if threads <= 1:
        list(map(do_strip, range(0, H, strip)))
    else:
        with threadpool_limits(1, user_api="blas"):
            with ThreadPoolExecutor(threads) as ex:
                list(ex.map(do_strip, range(0, H, strip)))
    return finish(num_f, den_f, lb_f, cov_f, stats, max(threads, 1))
