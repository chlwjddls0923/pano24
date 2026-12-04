"""24 perspective photos -> one 2048x1024 equirectangular panorama.

Input : a folder with the 24 photos only (864x648 JPG, unknown order / angles / field of view).
Output: 2048x1024 ERP PNG, gravity aligned.

Pipeline
  1. SIFT features, all-pairs matching, rotation-only RANSAC (field of view scanned over 72..77 deg)
  2. spanning tree + rotation-only bundle adjustment with one shared focal length
  3. the known 24-shot capture pattern is fitted to the rotations -> slot of every photo, gravity, heading
  4. photos that feature matching could not connect (plain walls / ceilings) are placed by direct
     pixel alignment against the mosaic of the placed photos, searching the hand-jitter range of each free slot
  5. vignetting removed (lens model of the capture simulation), per-photo gain / white balance from overlaps
  6. inverse-variance weighted multi-photo average (cosine taper at photo borders), rendered at 3x and
     box-filtered to 2048x1024; clipped highlights are filled from their surroundings

Usage: python stitch.py --images DIR --out result.png
"""
import ast
import itertools
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import malloc_tune                               # noqa: F401  before anything allocates: see malloc_tune.py
from blas_threads import threadpool_limits      # before numpy: see blas_threads.py

import numpy as np
import cv2
import threading
import early
import native as _native
if _native.LIB is None:
    # without the C library scipy is needed (assignment, k-d tree): ~0.3 s to import, first used after feature
    # matching, so it is loaded in the background.  With the library nothing of scipy is used in a normal run.
    threading.Thread(target=lambda: (__import__("scipy.optimize"), __import__("scipy.spatial")), daemon=True).start()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom import *
from register import extract_sift, match_desc, match_pairs, quantize_desc, ransac_rotation_batch, bundle_adjust, kabsch
from planfit import fit_plan, slot_distance, level_by_verticals, PLAN, R_NOM, POLE
from render import prep_photo, prep_all, LazyClips, estimate_gains, render_erp, gain_inputs, weight_table, dirs_cached
import dense as dn
import native
from native import ptr

T0 = time.time()
HOOKS = {"after_match": []}                   # called with the photos once matching is done (cores idle from then on)
BUDGET = {"total": 240.0, "render": 45.0}     # seconds; set from cfg in run()


def time_left():
    """Seconds left before the rendering stage has to start."""
    return BUDGET["total"] - BUDGET["render"] - (time.time() - T0)


def log(*a):
    print("[%6.1fs]" % (time.time() - T0), *a, flush=True)


JPEG_BYTES = {}                               # id(photo) -> file size


def load_images(images_dir):
    names = early.photo_names(images_dir)
    got = early.photos(images_dir, names)               # already read by the early start (stitch_gpu.py)?
    if got is None:
        with ThreadPoolExecutor(6) as ex:               # JPEG decoding releases the GIL
            got = list(ex.map(lambda n: early.read_photo(os.path.join(images_dir, n)), names))
    keep_n, keep_i = [], []
    for n_, (im, shp) in zip(names, got):
        if im is None:
            log(f"cannot read {n_}: ignored")
            continue
        if shp is not None:
            log(f"photo {n_} is {shp[1]}x{shp[0]}: resized to {W_IMG}x{H_IMG}")
        keep_n.append(n_); keep_i.append(im)
        JPEG_BYTES[id(im)] = os.path.getsize(os.path.join(images_dir, n_))
    if not keep_i:
        raise ValueError(f"no readable photo in {images_dir}")
    return keep_n, keep_i


def save_png(path, img_u8, fast=True):
    """Write `img_u8` (BGR) as a PNG at `path`, whatever its extension (readers go by content), creating the
    folder if needed.  fast: uncompressed PNG written directly (filter 0 + stored deflate blocks) - the same
    pixels as cv2.imwrite at compression 0 in about half the time; falls back to OpenCV if anything goes wrong."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    except OSError:
        pass
    if fast:
        try:
            import struct
            import zlib
            h, w = img_u8.shape[:2]
            raw = np.empty((h, 1 + 3 * w), np.uint8)
            raw[:, 0] = 0                                # filter type 0 on every row
            raw[:, 1:] = cv2.cvtColor(img_u8, cv2.COLOR_BGR2RGB).reshape(h, 3 * w)
            idat = zlib.compress(raw, 0)                 # level 0: stored blocks, no compression work
            chunk = lambda tag, data: struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(data, zlib.crc32(tag)))
            with open(path, "wb") as fh:
                fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
                fh.write(struct.pack(">I", len(idat)) + b"IDAT")
                fh.write(idat)
                fh.write(struct.pack(">I", zlib.crc32(idat, zlib.crc32(b"IDAT"))) + chunk(b"IEND", b""))
            return
        except Exception as e:
            log(f"fast PNG writer failed ({e!r}), using OpenCV")
    ok, buf = cv2.imencode(".png", img_u8, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    if not ok:
        raise IOError("PNG encoding failed")
    with open(path, "wb") as fh:
        fh.write(buf.tobytes())


PNG_NATIVE = True


def save_png_native(path, erp, scale):
    """The final steps in one C call: float image (BGR) -> 8 bit -> RGB -> a complete uncompressed PNG file in memory,
    then one write.  The same pixels as to_u8 + save_png.  False if it cannot be done (the caller then does that)."""
    try:
        if not (PNG_NATIVE and native.LIB is not None and erp.dtype == np.float32 and erp.flags.c_contiguous and erp.ndim == 3 and erp.shape[2] == 3):
            return False
        h, w = erp.shape[:2]
        buf = np.empty(native.LIB.png_size(h, w), np.uint8)
        n = native.LIB.png_rgb(ptr(erp), h, w, scale, ptr(buf), 4)
        if n != len(buf):
            return False
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        except OSError:
            pass
        with open(path, "wb") as fh:
            fh.write(buf)
        return True
    except Exception as e:
        log(f"native PNG writer failed ({e!r}), using the Python one")
        return False


# ------------------------------------------------------------------ feature stage
def feature_stage(imgs, cfg, after_match=None):
    n = len(imgs)
    pool = ThreadPoolExecutor(cfg["threads"])           # OpenCV and numpy BLAS release the GIL
    # the early start may already be extracting the features of these photos with these settings
    ahead = early.features(imgs, cfg["sift_contrast"], cfg["sift_nmax"], cfg["sift_scale"]) if cfg["sift_full_below_bytes"] <= 0 and cfg["sift_redo_below"] <= 0 else None
    cv_threads = early.RUN.cv_threads if early.RUN is not None else cv2.getNumThreads()    # the value before any of this
    cv2.setNumThreads(1)                                # one photo per core; OpenCV's own threads would only compete
    # most detailed photos first (JPEG size predicts the SIFT time), so that no core ends up alone with a slow one
    order = sorted(range(n), key=lambda i: -JPEG_BYTES.get(id(imgs[i]), 0))
    # sift_scale < 1: features from reduced photos (faster).  Photos with little texture (a small JPEG file) keep the
    # full size: they are the ones that are hard to place, and they have few features to lose
    full = cfg["sift_full_below_bytes"]
    sc = lambda i: 1.0 if JPEG_BYTES.get(id(imgs[i]), 0) < full else cfg["sift_scale"]
    done = None
    if ahead:
        got = ahead[0].wait()
        if got is not None:
            done = {i: got[k] for i, k in enumerate(ahead[1])}
    if done is None:
        done = dict(zip(order, pool.map(lambda i: extract_sift(cv2.cvtColor(imgs[i], cv2.COLOR_BGR2GRAY), contrast=cfg["sift_contrast"], nmax=cfg["sift_nmax"], scale=sc(i)), order)))
    if cfg["sift_scale"] != 1.0 and cfg["sift_redo_below"] > 0:
        # reduced photos lose fine features; photos that end up with few get the full-size extraction, so that the
        # ones that are hard to place keep everything they had
        few = [i for i in order if len(done[i][0]) < cfg["sift_redo_below"]]
        if few:
            done.update(zip(few, pool.map(lambda i: extract_sift(cv2.cvtColor(imgs[i], cv2.COLOR_BGR2GRAY), contrast=cfg["sift_contrast"], nmax=cfg["sift_nmax"]), few)))
            log(f"features: {len(few)} photo(s) with few features extracted again at full size")
    feats = [done[i] for i in range(n)]
    cv2.setNumThreads(cv_threads)
    log("features per photo: min %d  median %d  max %d" % (min(len(f[0]) for f in feats), np.median([len(f[0]) for f in feats]), max(len(f[0]) for f in feats)))
    k = cfg["match_nmax"]; k1 = min(cfg["match_first"] or k, k)
    allpairs = list(itertools.combinations(range(n), 2))
    with threadpool_limits(1, user_api="blas"):        # one BLAS thread per worker, else they oversubscribe (Jetson)
        putative = {}
        du8 = list(pool.map(lambda ft: quantize_desc(ft[1][:k]), feats)) if cfg["match_u8"] else None
        def match(pairs_, kk):
            ms = match_pairs(du8, pairs_, kk, ratio=cfg["ratio"], threads=cfg["threads"]) if du8 is not None else None
            if ms is None:                              # no compiled library: similarity matrices with numpy
                ms = list(pool.map(lambda ij: match_desc(feats[ij[0]][1][:kk], feats[ij[1]][1][:kk], ratio=cfg["ratio"]), pairs_))
            for (i, j), m in zip(pairs_, ms):
                putative.pop((i, j), None)
                if len(m) >= 6:
                    putative[(i, j)] = (feats[i][0][m[:, 0]], feats[j][0][m[:, 1]])
        match(allpairs, k1)
        if after_match is not None:
            after_match()                               # the cores are mostly idle from here on
        def verify(jobs):
            # one batched call on the main thread: the per-pair version is hundreds of small numpy calls per job,
            # which threads cannot speed up (they only fight for the GIL)
            tot = {}; res = {}
            rr = ransac_rotation_batch([(putative[ij][0], putative[ij][1], f, cfg["ransac_px"] / f) for ij, f in jobs], iters=cfg["ransac_iters"])
            for (ij, f), (R, inl) in zip(jobs, rr):
                if inl.sum() >= cfg["min_inliers"]:
                    res[(ij, f)] = (R, inl); tot[f] = tot.get(f, 0) + int(inl.sum())
            return tot, res
        # coarse field of view from the pairs with the most putative matches, then all pairs at that value
        keys = sorted(putative, key=lambda ij: -len(putative[ij][0]))
        tot, _ = verify([(ij, hfov_to_f(hf)) for hf in cfg["hfov_grid"] for ij in keys[:cfg["hfov_pairs"]]])
        hf0 = max((tot.get(hfov_to_f(hf), 0), hf) for hf in cfg["hfov_grid"])[1]
        f0 = hfov_to_f(hf0)
        tot, res = verify([(ij, f0) for ij in keys])
        pairs = {ij: v for (ij, _), v in res.items()}
        if k1 < k:
            # the first pass used the strongest k1 features only; photos it could not connect get the full pass
            # ... and so do pairs of connected photos that look in overlapping directions but did not verify:
            # a missing link lets groups of photos drift apart by more than the re-matching radius.
            tree, _ = spanning_tree(pairs, n, cfg["min_tree_edge"])
            weak = [i for i in range(n) if i not in tree]
            near = np.cos(np.radians(cfg["match_redo_deg"]))
            redo = []
            for (i, j) in allpairs:
                ni, nj = len(feats[i][0]), len(feats[j][0])
                if max(ni, nj) <= k1 or min(ni, nj) < cfg["min_tree_edge"]:
                    continue                            # nothing new to match / too few features to connect anything
                if i in weak or j in weak or ((i, j) not in pairs and tree[i][:, 2] @ tree[j][:, 2] > near):
                    redo.append((i, j))
            if redo:
                match(redo, k)
                for ij in redo:
                    pairs.pop(ij, None)
                t2, r2 = verify([(ij, f0) for ij in redo if ij in putative])
                pairs.update({ij: v for (ij, _), v in r2.items()})
                log(f"matching: {len(weak)} unconnected photo(s), {len(redo)} pairs re-matched with {k} features, {len(r2)} verified")
    pool.shutdown()
    log(f"matching: {len(pairs)} verified pairs, {sum(int(v[1].sum()) for v in pairs.values())} inliers, coarse hfov {hf0}")
    return feats, putative, pairs, f0


def spanning_tree(pairs, n, min_edge):
    """Rotations of the LARGEST connected group of photos (strongest edges first).  The strongest edge alone must
    not decide: it can belong to a small separate group, and all the other photos would be thrown away."""
    edges = sorted(((k, v) for k, v in pairs.items() if v[1].sum() >= min_edge), key=lambda kv: -kv[1][1].sum())
    best, best_root, seen = {}, None, set()
    for (r, _), _ in edges:
        if r in seen:
            continue
        R = {r: np.eye(3)}
        changed = True
        while changed:
            changed = False
            for (i, j), (Rij, inl) in edges:
                if i in R and j not in R:
                    R[j] = R[i] @ Rij.T; changed = True; break
                if j in R and i not in R:
                    R[i] = R[j] @ Rij; changed = True; break
        seen |= set(R)
        if len(R) > len(best):
            best, best_root = R, r
    return best, best_root


def global_poses(putative, pairs, f, n, cfg):
    R, root = spanning_tree(pairs, n, cfg["min_tree_edge"])
    placed = sorted(R)
    good = {}
    for (i, j), (Rij, inl) in pairs.items():
        if i in R and j in R and rot_angle_deg(Rij @ (R[j].T @ R[i]).T) < cfg["tree_consistency_deg"]:
            good[(i, j)] = inl
    Rarr = np.array([R.get(i, np.eye(3)) for i in range(n)])
    obs = [(i, j, putative[(i, j)][0][inl], putative[(i, j)][1][inl], 1.0) for (i, j), inl in good.items()]
    Rarr, f, e = bundle_adjust(Rarr, f, obs, fix=root, iters=40)
    log(f"bundle adjustment: {len(placed)} photos, {len(e)} matches, rms {np.sqrt((e ** 2).mean()):.2f} px, hfov {f_to_hfov(f):.3f}")
    return Rarr, f, placed, root, good


GUIDED_THREADS = 6


def guided_matches_native(feats, Rs, f, placed, radius, min_sim):
    nx, ny = int(W_IMG / radius) + 2, int(H_IMG / radius) + 2
    F = {}
    for i in placed:
        n = len(feats[i][0])
        if n:
            xy = np.ascontiguousarray(feats[i][0], np.float64); de = np.ascontiguousarray(feats[i][1], np.float32)
            st = np.empty(nx * ny + 1, np.int32); it = np.empty(n, np.int32)
            native.LIB.grid(ptr(xy), n, radius, nx, ny, ptr(st), ptr(it))
            F[i] = (xy, de, n, st, it)
    c95 = np.cos(np.radians(95.0)); obs = []
    pl = [(i, j) for i, j in itertools.combinations(placed, 2) if i in F and j in F and not Rs[i][:, 2] @ Rs[j][:, 2] < c95]
    if not pl:
        return obs
    # every pair in one C call (threads inside): hundreds of small calls from here would each hand the interpreter lock over
    nph = max(F) + 1
    adr = lambda k, dt=np.uint64: np.array([F[i][k].ctypes.data if i in F else 0 for i in range(nph)], dt)
    xy, de, st, it = adr(0), adr(1), adr(3), adr(4)
    cnt = np.array([F[i][2] if i in F else 0 for i in range(nph)], np.int32)
    pi = np.array([p[0] for p in pl], np.int32); pj = np.array([p[1] for p in pl], np.int32)
    M = np.ascontiguousarray(np.stack([Rs[j].T @ Rs[i] for i, j in pl]), np.float64)
    out_off = np.zeros(len(pl), np.int32); out_off[1:] = np.cumsum(cnt[pj])[:-1]
    tot = int(cnt[pj].sum()); oi = np.empty(tot, np.int32); oj = np.empty(tot, np.int32); out_m = np.zeros(len(pl), np.int32)
    native.LIB.guided_pairs(ptr(xy), ptr(de), ptr(cnt), ptr(st), ptr(it), nx, ny, ptr(pi), ptr(pj), len(pl), ptr(M), f, CX, CY, W_IMG, H_IMG,
                            radius, min_sim, ptr(out_off), ptr(oi), ptr(oj), ptr(out_m), GUIDED_THREADS)
    for (i, j), o, m in zip(pl, out_off, out_m):
        if m >= 4:
            obs.append((i, j, F[i][0][oi[o:o + m]], F[j][0][oj[o:o + m]], 1.0))
    return obs


def guided_matches(feats, Rs, f, placed, radius, min_sim):
    """Re-match features of overlapping photos using the current geometry."""
    if native.LIB is not None:
        return guided_matches_native(feats, Rs, f, placed, radius, min_sim)
    from scipy.spatial import cKDTree
    trees = {i: cKDTree(feats[i][0]) for i in placed if len(feats[i][0])}

    def pair(ij):
        i, j = ij
        xi, di = feats[i]; xj, dj = feats[j]
        c = pix_to_bearing(xi, f) @ (Rs[j].T @ Rs[i]).T
        ok = c[:, 2] > 0.2
        px = np.full(len(xi), -1e6); py = np.full(len(xi), -1e6)
        px[ok] = f * c[ok, 0] / c[ok, 2] + CX; py[ok] = -f * c[ok, 1] / c[ok, 2] + CY
        ok &= (px > -radius) & (px < W_IMG + radius) & (py > -radius) & (py < H_IMG + radius)
        ii = np.where(ok)[0]
        if len(ii) == 0:
            return None
        dist, nb = trees[j].query(np.stack([px[ii], py[ii]], 1), k=4, distance_upper_bound=radius)
        best_j = np.full(len(ii), -1); best_s = np.full(len(ii), -1.0)
        for k in range(nb.shape[1]):
            valid = np.isfinite(dist[:, k])
            if not valid.any():
                continue
            s = np.full(len(ii), -1.0)
            s[valid] = (di[ii[valid]] * dj[nb[valid, k]]).sum(1)
            upd = s > best_s
            best_s[upd] = s[upd]; best_j[upd] = nb[upd, k]
        keep = best_s > min_sim
        if keep.sum() == 0:
            return None
        ii, jj, ss = ii[keep], best_j[keep], best_s[keep]
        # one-to-one: keep the best partner for each feature of j
        order = np.argsort(-ss)
        _, first = np.unique(jj[order], return_index=True)
        sel = order[first]
        if len(sel) >= 4:
            return (i, j, xi[ii[sel]], xj[jj[sel]], 1.0)
        return None
    todo = [(placed[a], placed[b]) for a in range(len(placed)) for b in range(a + 1, len(placed))
            if placed[a] in trees and placed[b] in trees and Rs[placed[a]][:, 2] @ Rs[placed[b]][:, 2] >= np.cos(np.radians(95.0))]
    # plain loop: these are mostly small numpy calls, and threads were measured slower (they fight for the GIL)
    return [o for o in map(pair, todo) if o is not None]


# ------------------------------------------------------------------ main
def run(images_dir, out_path, cfg, dump=None):
    BUDGET["total"], BUDGET["render"] = cfg["budget_s"], cfg["render_reserve_s"]
    names, imgs = load_images(images_dir)
    n = len(imgs)
    log(f"{n} photos loaded")
    # the photos are prepared for blending in the background once matching is done (the pose steps that
    # follow run on one core); features come from the uint8 photos
    prep_pool = ThreadPoolExecutor(max(cfg["prep_threads"], 1)); prep_f = []
    def after_match():
        for h in HOOKS["after_match"]:
            try:
                h(imgs)
            except Exception as e:              # e.g. GPU set-up: the CPU path does not need it
                log(f"hook failed ({e!r}), continuing")
        if not cfg["prep_late"]:
            start_prep()
    def start_prep():
        prep_f.extend(prep_pool.submit(prep_all, im) for im in imgs)   # photo for blending + inputs of the gain estimate
        prep_pool.submit(dirs_cached, 1024, 512)
    feats, putative, pairs, f = feature_stage(imgs, cfg, after_match=after_match)
    if cfg["prep_late"]:
        # only now: during the verification and re-matching every core is busy, and this work would slow them down;
        # the pose steps that follow run on one core
        start_prep()
    Rs, f, placed, root, good = global_poses(putative, pairs, f, n, cfg)
    pyr_f = None
    # levels the direct alignment reads: 8 for the search, then the refinement (and polish) levels
    pyr_levels = {8} | set(cfg["place_refine_levels"]) | (set(cfg["polish_levels"]) if cfg["polish_sweeps"] > 0 else set())
    if len(placed) < n:                         # some photos will need direct alignment: build its pyramid meanwhile
        def build_pyr():
            pp = [p.result() for p in prep_f]
            return dn.Pyramid([p[0] for p in pp], [p[1] for p in pp], threads=cfg["threads"], levels=pyr_levels)
        pyr_f = ThreadPoolExecutor(1).submit(build_pyr)

    # --- capture pattern
    G, assign, dist, _ = fit_plan(Rs, placed, max_anchors=cfg["plan_anchors"])
    bad = [i for i in placed if dist[i] > cfg["max_slot_dist_deg"]]
    if bad:
        log("photos inconsistent with the capture pattern, re-placing them:", bad)
        placed = [i for i in placed if i not in bad]
        G, assign, dist, _ = fit_plan(Rs, placed, max_anchors=cfg["plan_anchors"])
    log(f"capture pattern fitted: {len(placed)} photos, max deviation {max(dist.values()):.1f} deg")

    # --- guided matching + bundle adjustment
    n_match = np.zeros(n, int)
    for rnd, (rad, sim) in enumerate(cfg["guided"]):
        obs = guided_matches(feats, Rs, f, placed, rad, sim)
        if not obs:
            break
        Rs, f, e = bundle_adjust(Rs, f, obs, fix=placed[0], iters=30, huber_px=cfg["huber_px"])
        n_match[:] = 0
        for o in obs:
            n_match[o[0]] += len(o[2]); n_match[o[1]] += len(o[2])
        log(f"guided matching round {rnd + 1}: {len(e)} matches, rms {np.sqrt((e ** 2).mean()):.2f} px, hfov {f_to_hfov(f):.3f}")
    if cfg["guided"]:
        G, assign, dist, _ = fit_plan(Rs, placed, G0=G)

    prep = [p.result() for p in prep_f]; prep_pool.shutdown()
    lins = [p[0] for p in prep]; sats = [p[1] for p in prep]; clips = LazyClips(imgs, [p[2] for p in prep]); gin = [p[3] for p in prep]
    threading.Thread(target=weight_table, args=(cfg["weight_kind"], cfg["feather_power"], f), daemon=True).start()   # f is final

    # --- photos without usable features: direct alignment in the free slots
    unplaced = [i for i in range(n) if i not in placed]
    pyr = None
    if unplaced or cfg["polish_sweeps"] > 0:
        pyr = pyr_f.result() if pyr_f is not None else dn.Pyramid(lins, sats, threads=cfg["threads"], levels=pyr_levels)
    dense_placed = []
    while unplaced:
        if time_left() < cfg["min_step_s"]:
            log(f"time budget: {len(unplaced)} photo(s) left out of the panorama:", [names[i] for i in unplaced])
            break
        gains = estimate_gains(lins, sats, Rs, f, idx=placed, pre=gin)
        free = [s for s in range(24) if s not in set(assign[i] for i in placed)]
        C = np.full((len(unplaced), len(free)), 1e9); cand = {}
        out_of_time = False
        jobs = [(a, b) for a in range(len(unplaced)) for b in range(len(free))]

        def search(ab):
            if time_left() < cfg["min_step_s"]:
                return None
            sv = views[free[ab[1]]]
            if sv.cov.mean() < cfg["dense_min_view_cov"]:
                # the placed photos barely reach this slot: no candidate can reach the 10% overlap anyway
                return 1e9, dn.slot_rotation(G, sv.yaw0, sv.pitch0, 0.0), 0.0
            return dn.coarse_search(pyr, unplaced[ab[0]], G, free[ab[1]], PLAN, placed, Rs, f, gains,
                                    view=views[free[ab[1]]], coarse_step=cfg["dense_coarse_step"], fine_span=cfg["dense_fine_span"])
        with threadpool_limits(1, user_api="blas"):
            with ThreadPoolExecutor(cfg["threads"]) as ex:
                views = dict(zip(free, ex.map(lambda s: dn.SlotView(pyr, G, s, PLAN, placed, Rs, f, gains), free)))
                found = list(ex.map(search, jobs))
        if any(r is None for r in found):
            out_of_time = True
        else:
            for (a, b), (c, R, ov) in zip(jobs, found):
                C[a, b] = c; cand[(a, b)] = R
        if out_of_time:
            log(f"time budget: {len(unplaced)} photo(s) left out of the panorama:", [names[i] for i in unplaced])
            break
        linear_sum_assignment = native.linear_sum_assignment    # scipy's algorithm in C (scipy itself without the library)
        r, cidx = linear_sum_assignment(np.minimum(C, 1e6))
        if cfg["dense_batch_margin"] and len(unplaced) > 1:
            # place every confident assignment of this round at once (finite cost, clear margin to the
            # photo's next-best slot); the rest is searched again next round with the new photos as reference
            acc = []
            for a, b in zip(r, cidx):
                alt = np.delete(C[a], b)
                mg = (alt.min() if len(alt) else 1e9) / max(C[a, b], 1e-6)
                if C[a, b] < 1e8 and mg >= cfg["dense_batch_margin"]:
                    acc.append((mg, a, b))
            if len(acc) > 1:
                acc_s = sorted(acc, reverse=True)
                # each photo is refined against the already placed photos only: independent, run in parallel
                with threadpool_limits(1, user_api="blas"):
                    with ThreadPoolExecutor(cfg["threads"]) as ex:
                        infos = [{} for _ in acc_s]
                        refined = list(ex.map(lambda t, inf: dn.refine(pyr, unplaced[t[1]], cand[(t[1], t[2])], placed, Rs, f, gains,
                                                                       levels=cfg["place_refine_levels"], method=cfg["refine_method"],
                                                                       max_move=cfg["refine_max_move"], info=inf, step_scale=cfg["refine_step"]), acc_s, infos))
                for (mg, a, b), (R, c2), inf in zip(acc_s, refined, infos):
                    i, s = unplaced[a], free[b]
                    Rs[i] = R; assign[i] = s; dense_placed.append(i)
                    log(f"photo {names[i]} placed by direct alignment in slot {s + 1} (cost {C[a, b]:.2f}, margin x{mg:.1f}, batch, refined by {inf.get('moved_deg', 0):.2f} deg)")
                for mg, a, b in acc:
                    placed.append(unplaced[a])
                unplaced = [i for i in unplaced if i not in placed]
                continue
        # most confident assignment first (largest margin to the best alternative slot of that photo)
        margins = []
        for a, b in zip(r, cidx):
            alt = np.delete(C[a], b)
            margins.append((alt.min() if len(alt) else 1e9) / max(C[a, b], 1e-6))
        k = int(np.argmax(margins))
        a, b = r[k], cidx[k]
        i, s = unplaced[a], free[b]
        inf = {}
        R, c2 = dn.refine(pyr, i, cand[(a, b)], placed, Rs, f, gains, levels=cfg["place_refine_levels"], method=cfg["refine_method"],
                          max_move=cfg["refine_max_move"], info=inf, step_scale=cfg["refine_step"])
        Rs[i] = R; assign[i] = s
        placed.append(i); unplaced.remove(i); dense_placed.append(i)
        log(f"photo {names[i]} placed by direct alignment in slot {s + 1} (cost {C[a, b]:.2f}, margin x{margins[k]:.1f}, refined by {inf.get('moved_deg', 0):.2f} deg)")
    placed = sorted(placed)
    left_out = sorted(unplaced)

    # --- sub-pixel polish by direct alignment: photos with few feature matches (or all photos)
    if cfg["polish_sweeps"] > 0:
        weak = [i for i in placed if cfg["polish_all"] or i in dense_placed or n_match[i] < cfg["polish_below_matches"]]
        for sweep in range(cfg["polish_sweeps"]):
            if not weak:
                break
            if time_left() < cfg["min_step_s"]:
                log("time budget: polish skipped"); break
            gains = estimate_gains(lins, sats, Rs, f, idx=placed, pre=gin)
            moved = []
            for i in weak:
                if time_left() < cfg["min_step_s"] * 0.25:
                    log("time budget: polish stopped early"); break
                others = [j for j in placed if j != i and Rs[i][:, 2] @ Rs[j][:, 2] > np.cos(np.radians(100.0))]
                R, c = dn.refine(pyr, i, Rs[i], others, Rs, f, gains, levels=cfg["polish_levels"])
                moved.append(rot_angle_deg(R @ Rs[i].T)); Rs[i] = R
            if moved:
                log(f"polish sweep {sweep + 1}: {len(moved)} photos, mean move {np.mean(moved):.4f} deg, max {np.max(moved):.4f} deg")

    # --- final frame, gains, rendering
    G, assign2, dist, _ = fit_plan(Rs, placed, G0=G)
    Rp = np.einsum("ij,njk->nik", G, Rs)
    if cfg["level_by_lines"]:
        # the capture-pattern fit leaves ~0.5 deg of tilt (hand jitter); vertical lines pin 'up' down much better,
        # and any residual rotation makes the scorer resample (blur) the whole panorama
        R_fix, li = level_by_verticals([cv2.cvtColor(imgs[i], cv2.COLOR_BGR2GRAY) for i in placed], Rp[placed], f)
        Rp = np.einsum("ij,njk->nik", R_fix, Rp)
        log(f"levelling by vertical lines: {li['lines']} lines, correction {li['corr_deg']:.3f} deg, used {li['used']}")
    gains = estimate_gains(lins, sats, Rp, f, idx=placed, pre=gin)
    log("gains estimated: min %.3f max %.3f" % (gains.min(), gains.max()))
    if dump:
        np.savez(dump, names=np.array(names), R=Rp, f=f, gains=gains, dense=np.array(dense_placed, int),
                 slots=np.array([assign2.get(i, -1) for i in range(n)]))
    if out_path is None:
        return
    st = {}
    erp = render_erp(lins, clips, Rp, f, gains, idx=placed, W=2048, ss=cfg["supersample"], power=cfg["feather_power"], kind=cfg["weight_kind"], threads=cfg["threads"],
                     gain_weight=cfg["gain_weight"], stats=st)
    assert erp.shape == (1024, 2048, 3)
    if not (cfg["fast_png"] and save_png_native(out_path, erp, float(cfg["output_scale"]))):
        if native.LIB is not None and erp.dtype == np.float32 and erp.flags.c_contiguous:
            out = np.empty(erp.shape, np.uint8)             # the two lines below in one pass over the image
            native.LIB.to_u8(ptr(erp), erp.size, float(cfg["output_scale"]), ptr(out), 4)
        else:
            erp = erp * cfg["output_scale"]
            out = np.clip(erp + 0.5, 0, 255).astype(np.uint8)
        save_png(out_path, out, fast=cfg["fast_png"])
    log(f"wrote {out_path}  (photos used {len(placed)}/{n}, uncovered {st['uncovered_fraction'] * 100:.3f}%, filled {st['filled_fraction'] * 100:.2f}%, hfov {f_to_hfov(f):.3f} deg)")


CFG = dict(
    # the feature settings live in early.py (2000 strongest features a photo; 4000 before: checked on 250 sets, mean
    # within 0.002, less to describe and match)
    sift_contrast=early.SIFT["contrast"], sift_nmax=early.SIFT["nmax"], ratio=0.82,
    # first matching pass with the strongest match_first features of every photo; photos it leaves unconnected and
    # pairs that look in overlapping directions (< match_redo_deg apart) without a verified match are matched
    # again with match_nmax features.  match_first=0: one pass with match_nmax for all pairs (previous behaviour)
    match_nmax=1000, match_first=500, match_redo_deg=75.0,
    # uint8 descriptors and one threaded C call for all pairs (False: float similarity matrices, as before)
    match_u8=True,
    # features from photos reduced to 0.9 of their size: 19% fewer pixels for SIFT (the slowest step).  Checked on 250
    # sets: mean quality within 0.002, no set more than 0.07 lower.  0.85 and 0.75 each lost a point on one set, and
    # mixing sizes inside a set (the two options that follow, left off) lost 20 points on one: do not go further.
    sift_scale=early.SIFT["scale"], sift_redo_below=0, sift_full_below_bytes=0,
    prep_late=True,
    prep_threads=4,                 # background preparation of the photos for blending (while the poses are computed)
    hfov_grid=[72, 73, 74, 75, 76, 77], ransac_px=2.5, ransac_iters=400, min_inliers=8,
    min_tree_edge=12, tree_consistency_deg=4.0, max_slot_dist_deg=10.5,
    guided=[(3.0, 0.75), (1.5, 0.7)], huber_px=1.5,
    polish_sweeps=0, polish_all=False, polish_below_matches=500, polish_levels=(2, 1),
    supersample=2, feather_power=0.15, weight_kind="ivar", gain_weight=True, output_scale=0.93,
    threads=6, plan_anchors=3, hfov_pairs=30, level_by_lines=False,
    # direct alignment.  dense_fine_span: half-width (deg) of the 1-deg grid searched around the best coarse
    # candidates (None = dense_coarse_step, previous behaviour).  refine_method: "pattern" = batched pattern
    # search, one GPU call per round, first step refine_step * level deg; "powell" = scipy Powell, one call per
    # evaluation (previous behaviour)
    dense_coarse_step=2.0, dense_fine_span=1.0, dense_batch_margin=5.0, dense_min_view_cov=0.05,
    place_refine_levels=(4,), refine_method="pattern", refine_step=0.24, refine_max_move=None,
    budget_s=240.0, render_reserve_s=45.0, min_step_s=20.0, fast_png=True,
)
# the previous behaviour of the three settings above, e.g. STITCH_SET="match_first=0;refine_method='powell';dense_fine_span=None"


def write_fallback(images_dir, out_path):
    """Last resort so that a PNG of the right size always exists: the mean colour of the photos."""
    try:
        _, imgs = load_images(images_dir)
        mean = np.mean([im.reshape(-1, 3).mean(0) for im in imgs], 0)
    except Exception:
        mean = np.full(3, 128.0)
    save_png(out_path, np.ascontiguousarray(np.tile(np.clip(mean, 0, 255).astype(np.uint8), (1024, 2048, 1))), fast=False)
    log(f"wrote fallback {out_path}")


def parse_settings(cfg, items):
    """key=value overrides from --set / STITCH_SET; a malformed entry is reported and skipped."""
    for kv in items:
        try:
            k, v = kv.strip().split("=", 1)
            cfg[k.strip()] = ast.literal_eval(v)
        except Exception as e:
            log(f"setting {kv!r} ignored ({e!r})")
    return cfg


def main_guarded(work, images_dir, out_path):
    """Run `work`; whatever happens (any exception, even SystemExit), a 2048x1024 PNG exists at out_path afterwards."""
    if out_path:
        try:
            if os.path.exists(out_path):
                os.remove(out_path)                     # a file from an earlier run must not pass as this run's result
        except OSError:
            pass
    try:
        work()
    except BaseException:
        import traceback
        traceback.print_exc()
    if out_path and not (os.path.isfile(out_path) and os.path.getsize(out_path) > 0):
        try:
            write_fallback(images_dir, out_path)
        except BaseException:
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump", default=None, help="optional .npz with the estimated poses (diagnostics)")
    ap.add_argument("--set", action="append", default=[], help="override a config value, e.g. --set feather_power=2")
    a = ap.parse_args()
    cfg = parse_settings(dict(CFG), a.set + [x for x in os.environ.get("STITCH_SET", "").split(";") if x.strip()])
    main_guarded(lambda: run(a.images, a.out, cfg, a.dump), a.images, a.out)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)                               # the PNG is written: skip interpreter teardown
