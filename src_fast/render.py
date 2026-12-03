"""Warping photos onto the sphere (ERP), photometric calibration and blending."""
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
from geom import *

_DIRS = {}


def dirs_cached(W, H):
    if (W, H) not in _DIRS:
        _DIRS[(W, H)] = erp_dirs(W, H).astype(np.float32)
    return _DIRS[(W, H)]


def footprint_rows(R, f, H, margin_deg=2.0):
    """Row range of the ERP (height H) touched by a photo with rotation R."""
    xs = np.linspace(0, W_IMG - 1, 40); ys = np.linspace(0, H_IMG - 1, 30)
    gx, gy = np.meshgrid(xs, ys)
    d = pix_to_bearing(np.stack([gx.ravel(), gy.ravel()], 1), f) @ R.T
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
    xs = np.linspace(0, W_IMG - 1, 40); ys = np.linspace(0, H_IMG - 1, 30)
    gx, gy = np.meshgrid(xs, ys)
    d = pix_to_bearing(np.stack([gx.ravel(), gy.ravel()], 1), f) @ R.T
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


def project_rows(R, f, W, H, v0, v1):
    """Photo pixel coordinates (x, y) for ERP rows v0:v1; inside = lands on the photo."""
    d = dirs_cached(W, H)[v0:v1].reshape(-1, 3)
    c = d @ R.astype(np.float32)                 # R^T d
    z = c[:, 2]
    ok = z > 0.05
    zs = np.where(ok, z, 1.0)
    x = (f * c[:, 0] / zs + CX).astype(np.float32)
    y = (-f * c[:, 1] / zs + CY).astype(np.float32)
    inside = ok & (x >= 0) & (x <= W_IMG - 1) & (y >= 0) & (y <= H_IMG - 1)
    shp = (v1 - v0, W)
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


def prep_photo(img_u8):
    """uint8 BGR photo -> (devignetted float32 image, per-pixel 'unreliable' mask, per-channel clip mask)."""
    sat = (img_u8.max(2) >= 250)
    clip = (img_u8 >= CLIP_LEVEL).astype(np.uint8)
    if CLIP_DILATE > 1:
        clip = cv2.dilate(clip, np.ones((CLIP_DILATE, CLIP_DILATE), np.uint8))
    clip = clip.astype(np.float32)
    lin = img_u8.astype(np.float32) / VIG[..., None]
    return lin, sat, clip


def estimate_gains(lins, sats, Rs, f, idx=None, W=1024, lam=1e-3, threads=6):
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
        x, y, inside = project_rows(Rs[i], f, W, H, v0, v1)
        small = cv2.GaussianBlur(lins[i], (0, 0), 1.5)
        col = cv2.remap(small, x, y, cv2.INTER_LINEAR)
        bad = cv2.dilate(sats[i].astype(np.uint8), np.ones((5, 5), np.uint8))
        dark = (lins[i].max(2) < 12).astype(np.uint8)
        b = cv2.remap(np.maximum(bad, dark).astype(np.float32), x, y, cv2.INTER_LINEAR)
        m = inside & (b < 0.01) & (x > 3) & (x < W_IMG - 4) & (y > 3) & (y < H_IMG - 4)
        return (v0, v1, col, m)
    dirs_cached(W, H)                           # fill the cache before the threads start

    def pair(ij):
        i, j = ij
        v0 = max(layers[i][0], layers[j][0]); v1 = min(layers[i][1], layers[j][1])
        if v1 - v0 < 4:
            return None
        ci = layers[i][2][v0 - layers[i][0]:v1 - layers[i][0]]; mi = layers[i][3][v0 - layers[i][0]:v1 - layers[i][0]]
        cj = layers[j][2][v0 - layers[j][0]:v1 - layers[j][0]]; mj = layers[j][3][v0 - layers[j][0]:v1 - layers[j][0]]
        m = mi & mj
        wsum = float((m * coslat[v0:v1]).sum())
        if wsum < 150:
            return None
        wm = (m * coslat[v0:v1])[..., None]
        return wsum, (ci * wm).sum((0, 1)), (cj * wm).sum((0, 1))
    pairs = [(idx[a], idx[b_]) for a in range(len(idx)) for b_ in range(a + 1, len(idx))]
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


def fill_pushpull(val, wgt, thr=0.5):
    """Smoothly fill pixels with wgt < thr from their surroundings (pyramid push-pull). Horizontal wrap."""
    H, W = val.shape
    pad = W // 4
    v = np.concatenate([val[:, -pad:], val, val[:, :pad]], 1) * 1.0
    w = np.concatenate([wgt[:, -pad:], wgt, wgt[:, :pad]], 1) * 1.0
    levels = [(v * w, w)]
    while min(levels[-1][0].shape) > 8:
        a, b = levels[-1]
        sz = ((a.shape[1] + 1) // 2, (a.shape[0] + 1) // 2)
        levels.append((cv2.resize(a, sz, interpolation=cv2.INTER_AREA), cv2.resize(b, sz, interpolation=cv2.INTER_AREA)))
    a, b = levels[-1]
    cur = a / np.maximum(b, 1e-6)
    if (b <= 1e-6).any():
        cur[b <= 1e-6] = a.sum() / max(b.sum(), 1e-6)
    for a, b in reversed(levels[:-1]):
        up = cv2.resize(cur, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
        alpha = np.clip(b / thr, 0, 1)
        cur = alpha * (a / np.maximum(b, 1e-6)) + (1 - alpha) * up
    return cur[:, pad:pad + W].astype(np.float32)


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
    gy, gx = np.mgrid[0:H_IMG, 0:W_IMG].astype(np.float32)
    wtab = np.maximum(weight_map(gx, gy, kind, power, f), 0).astype(np.float32)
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
    known = den_f > 1e-5
    out = np.where(known, num_f / np.maximum(den_f, 1e-9), 0).astype(np.float32)
    n_fill = int((~known).sum())
    if n_fill:
        white = [np.percentile(out[..., c][known[..., c]], 99.95) if known[..., c].any() else 255.0 for c in range(3)]
        hi = [np.maximum(white[c], lb_f[..., c]) for c in range(3)]
        est = out.copy(); kn = known.copy()
        # 1) pixels where only some channels are clipped: keep the colour of the surroundings, i.e. fill the
        #    channel ratio (smooth even where brightness is not) and multiply by a measured channel
        nk = known.sum(2)
        partial = (nk > 0) & (nk < 3)
        if partial.any():
            acc = np.zeros_like(out); cnt = np.zeros_like(out)
            for c in range(3):
                for k in range(3):
                    if k == c:
                        continue
                    need = partial & ~known[..., c] & known[..., k]
                    if not need.any():
                        continue
                    # clipped pixels are bright: take the colour ratio from other bright pixels only
                    both = known[..., c] & known[..., k] & (out[..., k] > 0.85 * white[k])
                    if both.sum() < 500:
                        both = known[..., c] & known[..., k] & (out[..., k] > 8)
                    if both.sum() < 100:
                        continue
                    ratio = np.where(both, out[..., c] / np.maximum(out[..., k], 1e-3), 0).astype(np.float32)
                    rf = fill_pushpull(ratio, both.astype(np.float32))
                    acc[..., c][need] += (out[..., k] * rf)[need]; cnt[..., c][need] += 1
            got = cnt > 0
            for c in range(3):
                g_ = got[..., c]
                if g_.any():
                    v = acc[..., c][g_] / cnt[..., c][g_]
                    est[..., c][g_] = np.clip(v, lb_f[..., c][g_], hi[c][g_])
            kn |= got
        # 2) whatever is still unknown: smooth fill from fully known pixels (same support for all channels,
        #    so no colour cast), kept above the lower bound given by the clipped photos
        rest = ~kn
        if rest.any():
            full = kn.all(2).astype(np.float32)
            for c in range(3):
                if not rest[..., c].any():
                    continue
                fill = np.clip(fill_pushpull(est[..., c] * full, full), lb_f[..., c], hi[c])
                est[..., c][rest[..., c]] = fill[rest[..., c]]
        out = est
    if stats is not None:
        if stats.get("debug"):
            stats["known"] = known; stats["lb"] = lb_f
        stats["filled_fraction"] = n_fill / (3.0 * H * W)
        stats["uncovered_fraction"] = float((cov_f == 0).mean())
    return out
