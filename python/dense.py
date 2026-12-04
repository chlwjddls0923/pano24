"""Direct (pixel-based) alignment of a photo against the mosaic of already placed photos.
Used for photos with too little texture for feature matching, and for the final sub-pixel polish."""
import numpy as np
import cv2
from geom import *
from render import weight_map as feather

LEVELS = (8, 4, 2, 1)


class Pyramid:
    def __init__(self, lins, sats, threads=6, levels=None):
        """levels: the pyramid levels that will be read (default all).  The others are not built: each costs a pass
        over every photo, and this object is waited for when photos need direct alignment."""
        LEVELS = tuple(s for s in globals()["LEVELS"] if levels is None or s in levels)
        self.n = len(lins)
        self.img = {s: [] for s in LEVELS}
        self.bad = {s: [] for s in LEVELS}
        self._tgt = {}

        def levels(ls):                     # one photo; photos are independent -> threads (OpenCV releases the GIL)
            lin, sat = ls
            bad_full = (cv2.dilate(sat.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) | (lin.max(2) < 6)
            out = {}
            for s in LEVELS:
                if s == 1:
                    out[s] = (lin, bad_full.astype(np.float32))
                else:
                    out[s] = (cv2.resize(lin, (W_IMG // s, H_IMG // s), interpolation=cv2.INTER_AREA),
                              cv2.resize(bad_full.astype(np.float32), (W_IMG // s, H_IMG // s), interpolation=cv2.INTER_AREA))
            return out
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(threads) as ex:
            for out in ex.map(levels, zip(lins, sats)):
                for s in LEVELS:
                    self.img[s].append(out[s][0]); self.bad[s].append(out[s][1])


    def target(self, i, s, f, stride=1):
        """Samples of photo i at level s (the same for every slot it is tried in)."""
        key = (i, s, float(f), stride)
        if key not in self._tgt:
            self._tgt[key] = Target(self, i, s, f, stride)
        return self._tgt[key]


def remap_any(img, x, y, interp=cv2.INTER_LINEAR, border=cv2.BORDER_REPLICATE):
    """cv2.remap for maps of any shape/size (OpenCV limits map width to 32767)."""
    shp = x.shape
    xf = np.ascontiguousarray(x, np.float32).ravel(); yf = np.ascontiguousarray(y, np.float32).ravel()
    n = xf.size; cols = 4096
    pad = (-n) % cols
    if pad:
        xf = np.concatenate([xf, np.zeros(pad, np.float32)]); yf = np.concatenate([yf, np.zeros(pad, np.float32)])
    out = cv2.remap(img, xf.reshape(-1, cols), yf.reshape(-1, cols), interp, borderMode=border, borderValue=0)
    out = out.reshape((-1,) + out.shape[2:])[:n]
    return out.reshape(shp + out.shape[1:])


def view_rays(fv, w, h):
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    d = np.stack([(xs - (w - 1) / 2) / fv, -(ys - (h - 1) / 2) / fv, np.ones_like(xs)], -1)
    return d


def reference_view(pyr, s, Rv, fv, w, h, src, Rs, f, gains):
    """Render the gain-normalised photos `src` into a virtual pinhole view (cam->world Rv, focal fv)."""
    rays = view_rays(fv, w, h).reshape(-1, 3)
    num = np.zeros((h * w, 3), np.float32); den = np.zeros(h * w, np.float32)
    # a photo can only appear in the view if its axis is within (half diagonal of the photo + of the view) of the
    # view's axis: the others are skipped before any per-ray work (they would end in `not ok.any()` below)
    reach = np.cos(min(np.pi, np.arctan(np.hypot(W_IMG, H_IMG) / 2.0 / f) + np.arctan(np.hypot(w, h) / 2.0 / fv) + np.radians(2.0)))
    for i in src:
        if float(Rs[i][:, 2] @ Rv[:, 2]) < reach:
            continue
        c = rays @ (Rs[i].T @ Rv).T.astype(np.float32)          # ray in camera i
        z = c[:, 2]
        ok = z > 0.05
        zs = np.where(ok, z, 1.0)
        x = f * c[:, 0] / zs + CX; y = -f * c[:, 1] / zs + CY
        m = max(1.0, s * 0.5)
        ok &= (x >= m) & (x <= W_IMG - 1 - m) & (y >= m) & (y <= H_IMG - 1 - m)
        if not ok.any():
            continue
        xs_ = ((x + 0.5) / s - 0.5).astype(np.float32); ys_ = ((y + 0.5) / s - 0.5).astype(np.float32)
        col = remap_any(pyr.img[s][i], xs_, ys_)
        bad = remap_any(pyr.bad[s][i], xs_, ys_)
        wgt = (feather(x, y) + 1e-3) * ok * (bad < 0.02)
        num += col / gains[i][None, :].astype(np.float32) * wgt[:, None]
        den += wgt
    cov = den > 1e-4
    V = np.zeros_like(num)
    V[cov] = num[cov] / den[cov][:, None]
    return V.reshape(h, w, 3), cov.reshape(h, w).astype(np.float32)


class Target:
    """Samples of the photo to be aligned at pyramid level s."""
    def __init__(self, pyr, i, s, f, stride=1):
        img = pyr.img[s][i]; bad = pyr.bad[s][i]
        hs, ws = img.shape[:2]
        ys, xs = np.mgrid[0:hs:stride, 0:ws:stride]
        xf = (xs.ravel() + 0.5) * s - 0.5; yf = (ys.ravel() + 0.5) * s - 0.5
        self.rays = pix_to_bearing(np.stack([xf, yf], 1), f).astype(np.float32)
        self.col = img[ys.ravel(), xs.ravel()].astype(np.float32)
        self.ok = bad[ys.ravel(), xs.ravel()] < 0.02
        self.N = len(xf)


def eval_candidates(tgt, R_batch, V, cov, Rv, fv, T=20.0, min_overlap=0.10, gain_lim=(0.72, 1.38), chunk=128, return_gain=False):
    """Cost of placing the target photo at each rotation in R_batch (B,3,3): truncated mean squared
    colour difference to the reference view after the best per-channel gain."""
    h, w = V.shape[:2]
    B = len(R_batch)
    costs = np.full(B, 1e9); overlap = np.zeros(B); gains_out = np.ones((B, 3))
    for b0 in range(0, B, chunk):
        Rb = np.asarray(R_batch[b0:b0 + chunk])
        M = np.einsum("ji,bjk->bik", Rv, Rb).astype(np.float32)          # Rv^T R
        v = np.matmul(tgt.rays[None], M.transpose(0, 2, 1))              # (b,N,3), BLAS
        z = v[..., 2]
        ok = z > 0.05
        zs = np.where(ok, z, 1.0)
        px = fv * v[..., 0] / zs + (w - 1) / 2; py = -fv * v[..., 1] / zs + (h - 1) / 2
        ok &= (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
        px = px.astype(np.float32); py = py.astype(np.float32)
        ref = remap_any(V, px, py, border=cv2.BORDER_CONSTANT)
        c = remap_any(cov, px, py, border=cv2.BORDER_CONSTANT)
        val = ok & (c > 0.999) & tgt.ok[None, :]
        nval = val.sum(1)
        U = tgt.col[None]                                                # (1,N,3)
        vf = val.astype(np.float32)
        sUU = vf @ (tgt.col * tgt.col)                                    # (b,3)
        sUV = np.einsum("bn,bnc->bc", vf, ref * U)
        g = np.clip(sUV / np.maximum(sUU, 1e-6), gain_lim[0], gain_lim[1])       # (b,3)
        e2 = ((U * g[:, None, :] - ref) ** 2).mean(2)                    # (b,N)
        e2 = np.minimum(e2, T * T) * val
        cst = e2.sum(1) / np.maximum(nval, 1)
        good = nval >= min_overlap * tgt.ok.sum()
        costs[b0:b0 + chunk] = np.where(good, cst, 1e9)
        overlap[b0:b0 + chunk] = nval / max(tgt.ok.sum(), 1)
        gains_out[b0:b0 + chunk] = g
    if return_gain:
        return costs, overlap, gains_out
    return costs, overlap


def slot_rotation(G, yaw, pitch, roll):
    """Rotation in the estimation frame for plan-frame angles (G maps est frame -> plan frame)."""
    return G.T @ pose_to_R(yaw, pitch, roll)


def make_virtual_view(G, slot_yaw, slot_pitch, f, s, margin_deg=8.0):
    """Virtual camera at the nominal slot direction, wide enough for the photo plus jitter."""
    pole = abs(slot_pitch) == 90
    Rv = slot_rotation(G, slot_yaw, slot_pitch, 0.0)
    fv = f / s
    if pole:
        half = np.degrees(np.arctan(np.hypot(W_IMG, H_IMG) / 2 / f)) + margin_deg
        w = h = int(2 * fv * np.tan(np.radians(min(half, 62.0)))) + 2
    else:
        hx = np.degrees(np.arctan(W_IMG / 2 / f)) + margin_deg + 3
        hy = np.degrees(np.arctan(H_IMG / 2 / f)) + margin_deg + 3
        w = int(2 * fv * np.tan(np.radians(min(hx, 62.0)))) + 2
        h = int(2 * fv * np.tan(np.radians(min(hy, 62.0)))) + 2
    return Rv, fv, w, h


def _pole_cands(G, pitch0, yaws, tilts_a, tilts_b):
    base = slot_rotation(G, 0.0, pitch0, 0.0)
    # the same products as one call per candidate, in the same order (y outermost), without thousands of small calls
    tilt = base @ expm(np.radians(np.array([[a, b, 0.0] for a in tilts_a for b in tilts_b])))
    spin = np.array([rot_z(np.radians(y)) for y in yaws])
    return (tilt[None] @ spin[:, None]).reshape(-1, 3, 3)


def _slot_cands(G, yaw0, pitch0, dys, dps, drs):
    ry = np.array([rot_y(np.radians(yaw0 + dy)) for dy in dys]); rx = np.array([rot_x(np.radians(pitch0 + dp)) for dp in dps])
    rz = np.array([rot_z(np.radians(dr)) for dr in drs])
    R = (ry[:, None] @ rx[None])[:, :, None] @ rz[None, None]           # (yaw, pitch, roll) order of slot_rotation
    return (G.T @ R).reshape(-1, 3, 3)


class SlotView:
    """Reference view of the placed photos around one slot (shared by all candidate photos)."""
    def __init__(self, pyr, G, slot, plan, placed, Rs, f, gains, s=8):
        self.yaw0, self.pitch0 = plan[slot]
        self.Rv, self.fv, w, h = make_virtual_view(G, self.yaw0, self.pitch0, f, s)
        self.V, self.cov = reference_view(pyr, s, self.Rv, self.fv, w, h, placed, Rs, f, gains)
        self.G, self.s = G, s
        self.pole = abs(self.pitch0) == 90
        self.cands = {}                 # coarse candidates of this slot, shared by all photos tried in it


def coarse_search(pyr, i, G, slot, plan, placed, Rs, f, gains, s=8, step=1.0, span=6.0, T=20.0,
                  view=None, coarse_step=None, topk=8, fine_span=None):
    """Search over the hand-jitter range of a slot.  Returns (cost, R, overlap).
    coarse_step=None: exhaustive grid at `step` (original).  Otherwise a grid at coarse_step followed by a
    local grid at `step` around the best candidate."""
    sv = view or SlotView(pyr, G, slot, plan, placed, Rs, f, gains, s)
    tgt = pyr.target(i, sv.s, f)
    ev = lambda C: eval_candidates(tgt, C, sv.V, sv.cov, sv.Rv, sv.fv, T=T)
    rng = lambda st: np.arange(-span, span + 1e-6, st)
    cands = sv.cands.get((coarse_step, step, span))
    if cands is None:
        if sv.pole:
            if coarse_step is None:
                cands = _pole_cands(G, sv.pitch0, np.arange(0, 360, 2.0), rng(2.0), rng(2.0))
            else:
                cands = _pole_cands(G, sv.pitch0, np.arange(0, 360, 2 * coarse_step), rng(2 * coarse_step), rng(2 * coarse_step))
        else:
            cands = _slot_cands(G, sv.yaw0, sv.pitch0, *(rng(step if coarse_step is None else coarse_step),) * 3)
        sv.cands[(coarse_step, step, span)] = cands
    costs, ov = ev(cands)
    k = int(np.argmin(costs))
    if coarse_step is not None and costs[k] < 1e8:
        # local grids around the `topk` best coarse candidates (in their own frames)
        if sv.pole:
            loc = np.arange(-coarse_step, coarse_step + 1e-6, 2.0)
            loc_y = np.arange(-2 * coarse_step, 2 * coarse_step + 1e-6, 2.0)
            local = [rot_z(np.radians(dy)) @ expm(np.radians([a, b, 0.0])) for dy in loc_y for a in loc for b in loc]
        else:
            fs = coarse_step if fine_span is None else fine_span
            loc = np.arange(-fs, fs + 1e-6, step)
            local = [expm(np.radians([a, b, c])) for a in loc for b in loc for c in loc]
        local = np.array(local)
        best = np.argsort(costs)[:topk]
        best = best[costs[best] < 1e8]
        fine = np.concatenate([np.einsum("ij,ljk->lik", cands[b], local) for b in best])
        c2, ov2 = ev(fine)
        k2 = int(np.argmin(c2))
        if c2[k2] < costs[k]:
            return float(c2[k2]), fine[k2], float(ov2[k2])
    return float(costs[k]), cands[k], float(ov[k])


_NEIGHBOURS = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)], float)


def pattern_search(fun_batch, c0, step, xtol, max_rounds=60, max_move=None):
    """Minimise a function of 3 parameters.  Every round evaluates the 26 neighbours of the current point at
    the current step as ONE batch (one GPU call instead of one call per evaluation as in Powell's method);
    the point moves to the best neighbour, or the step is halved when no neighbour is better."""
    p = np.zeros(3); c = c0
    for _ in range(max_rounds):
        P = p[None] + step * _NEIGHBOURS
        cs = fun_batch(P)
        if max_move is not None:                # stay near the start: flat costs (plain floors) let the point drift
            cs = np.where(np.abs(P).max(1) <= max_move + 1e-9, cs, 1e9)
        k = int(np.argmin(cs))
        if cs[k] < c:
            p, c = P[k], float(cs[k])
        else:
            step *= 0.5
            if step < xtol:
                break
    return p, c


def refine(pyr, i, R0, src, Rs, f, gains, levels=(4, 2), T=20.0, stride={8: 1, 4: 1, 2: 1, 1: 2}, min_overlap=0.08, xtol_deg=0.003,
           method="powell", max_move=None, info=None, step_scale=0.12):
    """Local refinement of a rotation (coarse to fine) against the photos in `src`."""
    R = R0.copy()
    last = None
    for s in levels:
        # virtual view = the photo's own current pose, slightly enlarged
        fv = f / s
        w = W_IMG // s + int(16 / s) + 8; h = H_IMG // s + int(16 / s) + 8
        Rv = R.copy()
        V, cov = reference_view(pyr, s, Rv, fv, w, h, src, Rs, f, gains)
        tgt = Target(pyr, i, s, f, stride=stride.get(s, 1))

        def fun(p):
            Rc = R @ expm(np.radians(p))
            c, _ = eval_candidates(tgt, Rc[None], V, cov, Rv, fv, T=T, min_overlap=min_overlap)
            return c[0]
        c0 = fun(np.zeros(3))
        if c0 >= 1e8:
            continue
        init_step = (0.12 if method != "pattern" else step_scale) * s          # degrees
        if method == "pattern":
            fb = lambda P: eval_candidates(tgt, R[None] @ expm(np.radians(P)), V, cov, Rv, fv, T=T, min_overlap=min_overlap)[0]
            px, cx = pattern_search(fb, c0, init_step, xtol_deg, max_move=max_move)
            R = R @ expm(np.radians(px)); last = float(cx)
            continue
        from scipy.optimize import minimize
        res = minimize(fun, np.zeros(3), method="Powell",
                       options={"xtol": xtol_deg, "ftol": 1e-6, "maxfev": 400, "direc": np.eye(3) * init_step})
        if res.fun <= c0:
            R = R @ expm(np.radians(res.x))
            last = float(res.fun)
        else:
            last = float(c0)
    if info is not None:
        info["moved_deg"] = float(rot_angle_deg(R @ R0.T))
    return R, last
