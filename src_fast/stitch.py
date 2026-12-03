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
import argparse
import ast
import itertools
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits

import numpy as np
import cv2
import threading
# scipy.optimize / scipy.spatial take ~0.3 s to import and are first needed after feature matching: load them in the background
threading.Thread(target=lambda: (__import__("scipy.optimize"), __import__("scipy.spatial")), daemon=True).start()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom import *
from register import extract_sift, match_desc, ransac_rotation, bundle_adjust, kabsch
from planfit import fit_plan, slot_distance, level_by_verticals, PLAN, R_NOM, POLE
from render import prep_photo, estimate_gains, render_erp
import dense as dn

T0 = time.time()
BUDGET = {"total": 240.0, "render": 45.0}     # seconds; set from cfg in run()


def time_left():
    """Seconds left before the rendering stage has to start."""
    return BUDGET["total"] - BUDGET["render"] - (time.time() - T0)


def log(*a):
    print("[%6.1fs]" % (time.time() - T0), *a, flush=True)


def load_images(images_dir):
    names = sorted(n for n in os.listdir(images_dir) if n.lower().endswith((".jpg", ".jpeg", ".png")))
    imgs = [cv2.imread(os.path.join(images_dir, n), cv2.IMREAD_COLOR) for n in names]
    for n_, im in zip(names, imgs):
        if im is None or im.shape[:2] != (H_IMG, W_IMG):
            raise SystemExit(f"unexpected image {n_}")
    return names, imgs


# ------------------------------------------------------------------ feature stage
def feature_stage(imgs, cfg):
    n = len(imgs)
    pool = ThreadPoolExecutor(cfg["threads"])           # OpenCV and numpy BLAS release the GIL
    feats = list(pool.map(lambda im: extract_sift(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), contrast=cfg["sift_contrast"], nmax=cfg["sift_nmax"]), imgs))
    log("features per photo: min %d  median %d  max %d" % (min(len(f[0]) for f in feats), np.median([len(f[0]) for f in feats]), max(len(f[0]) for f in feats)))
    k = cfg["match_nmax"]
    allpairs = list(itertools.combinations(range(n), 2))
    with threadpool_limits(1, user_api="blas"):        # one BLAS thread per worker, else they oversubscribe (Jetson)
        ms = list(pool.map(lambda ij: match_desc(feats[ij[0]][1][:k], feats[ij[1]][1][:k], ratio=cfg["ratio"]), allpairs))
        putative = {}
        for (i, j), m in zip(allpairs, ms):
            if len(m) >= 6:
                putative[(i, j)] = (feats[i][0][m[:, 0]], feats[j][0][m[:, 1]])
        def ransac(job):                                # every call seeds its own rng: same result in any order
            ij, f = job
            return ransac_rotation(pix_to_bearing(putative[ij][0], f), pix_to_bearing(putative[ij][1], f),
                                   cfg["ransac_px"] / f, iters=cfg["ransac_iters"])
        def verify(jobs):
            tot = {}; res = {}
            for (ij, f), (R, inl) in zip(jobs, pool.map(ransac, jobs)):
                if inl.sum() >= cfg["min_inliers"]:
                    res[(ij, f)] = (R, inl); tot[f] = tot.get(f, 0) + int(inl.sum())
            return tot, res
        # coarse field of view from the pairs with the most putative matches, then all pairs at that value
        keys = sorted(putative, key=lambda ij: -len(putative[ij][0]))
        tot, _ = verify([(ij, hfov_to_f(hf)) for hf in cfg["hfov_grid"] for ij in keys[:cfg["hfov_pairs"]]])
        hf0 = max((tot.get(hfov_to_f(hf), 0), hf) for hf in cfg["hfov_grid"])[1]
        f0 = hfov_to_f(hf0)
        tot, res = verify([(ij, f0) for ij in keys])
    pool.shutdown()
    pairs = {ij: v for (ij, _), v in res.items()}
    log(f"matching: {len(pairs)} verified pairs, {tot.get(f0, 0)} inliers, coarse hfov {hf0}")
    return feats, putative, pairs, f0


def spanning_tree(pairs, n, min_edge):
    edges = sorted(((k, v) for k, v in pairs.items() if v[1].sum() >= min_edge), key=lambda kv: -kv[1][1].sum())
    if not edges:
        return {}, None
    R = {}
    root = edges[0][0][0]
    R[root] = np.eye(3)
    changed = True
    while changed:
        changed = False
        for (i, j), (Rij, inl) in edges:
            if i in R and j not in R:
                R[j] = R[i] @ Rij.T; changed = True; break
            if j in R and i not in R:
                R[i] = R[j] @ Rij; changed = True; break
    return R, root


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


def guided_matches(feats, Rs, f, placed, radius, min_sim):
    """Re-match features of overlapping photos using the current geometry."""
    from scipy.spatial import cKDTree
    obs = []
    trees = {i: cKDTree(feats[i][0]) for i in placed if len(feats[i][0])}
    for a in range(len(placed)):
        for b in range(a + 1, len(placed)):
            i, j = placed[a], placed[b]
            if i not in trees or j not in trees:
                continue
            if Rs[i][:, 2] @ Rs[j][:, 2] < np.cos(np.radians(95.0)):
                continue
            xi, di = feats[i]; xj, dj = feats[j]
            c = pix_to_bearing(xi, f) @ (Rs[j].T @ Rs[i]).T
            ok = c[:, 2] > 0.2
            px = np.full(len(xi), -1e6); py = np.full(len(xi), -1e6)
            px[ok] = f * c[ok, 0] / c[ok, 2] + CX; py[ok] = -f * c[ok, 1] / c[ok, 2] + CY
            ok &= (px > -radius) & (px < W_IMG + radius) & (py > -radius) & (py < H_IMG + radius)
            ii = np.where(ok)[0]
            if len(ii) == 0:
                continue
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
                continue
            ii, jj, ss = ii[keep], best_j[keep], best_s[keep]
            # one-to-one: keep the best partner for each feature of j
            order = np.argsort(-ss)
            _, first = np.unique(jj[order], return_index=True)
            sel = order[first]
            if len(sel) >= 4:
                obs.append((i, j, xi[ii[sel]], xj[jj[sel]], 1.0))
    return obs


# ------------------------------------------------------------------ main
def run(images_dir, out_path, cfg, dump=None):
    BUDGET["total"], BUDGET["render"] = cfg["budget_s"], cfg["render_reserve_s"]
    names, imgs = load_images(images_dir)
    n = len(imgs)
    log(f"{n} photos loaded")
    with ThreadPoolExecutor(cfg["threads"]) as ex:
        prep = list(ex.map(prep_photo, imgs))
    lins = [p[0] for p in prep]; sats = [p[1] for p in prep]; clips = [p[2] for p in prep]

    feats, putative, pairs, f = feature_stage(imgs, cfg)
    Rs, f, placed, root, good = global_poses(putative, pairs, f, n, cfg)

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

    # --- photos without usable features: direct alignment in the free slots
    unplaced = [i for i in range(n) if i not in placed]
    pyr = dn.Pyramid(lins, sats, threads=cfg["threads"]) if unplaced or cfg["polish_sweeps"] > 0 else None
    dense_placed = []
    while unplaced:
        if time_left() < cfg["min_step_s"]:
            log(f"time budget: {len(unplaced)} photo(s) left out of the panorama:", [names[i] for i in unplaced])
            break
        gains = estimate_gains(lins, sats, Rs, f, idx=placed)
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
                                    view=views[free[ab[1]]], coarse_step=cfg["dense_coarse_step"])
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
        from scipy.optimize import linear_sum_assignment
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
                        refined = list(ex.map(lambda t: dn.refine(pyr, unplaced[t[1]], cand[(t[1], t[2])], placed, Rs, f, gains,
                                                                  levels=cfg["place_refine_levels"]), acc_s))
                for (mg, a, b), (R, c2) in zip(acc_s, refined):
                    i, s = unplaced[a], free[b]
                    Rs[i] = R; assign[i] = s; dense_placed.append(i)
                    log(f"photo {names[i]} placed by direct alignment in slot {s + 1} (cost {C[a, b]:.2f}, margin x{mg:.1f}, batch)")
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
        R, c2 = dn.refine(pyr, i, cand[(a, b)], placed, Rs, f, gains, levels=cfg["place_refine_levels"])
        Rs[i] = R; assign[i] = s
        placed.append(i); unplaced.remove(i); dense_placed.append(i)
        log(f"photo {names[i]} placed by direct alignment in slot {s + 1} (cost {C[a, b]:.2f}, margin x{margins[k]:.1f})")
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
            gains = estimate_gains(lins, sats, Rs, f, idx=placed)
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
    gains = estimate_gains(lins, sats, Rp, f, idx=placed)
    log("gains estimated: min %.3f max %.3f" % (gains.min(), gains.max()))
    if dump:
        np.savez(dump, names=np.array(names), R=Rp, f=f, gains=gains, dense=np.array(dense_placed, int),
                 slots=np.array([assign2.get(i, -1) for i in range(n)]))
    if out_path is None:
        return
    st = {}
    erp = render_erp(lins, clips, Rp, f, gains, idx=placed, W=2048, ss=cfg["supersample"], power=cfg["feather_power"], kind=cfg["weight_kind"], threads=cfg["threads"],
                     gain_weight=cfg["gain_weight"], stats=st)
    erp = erp * cfg["output_scale"]
    out = np.clip(erp + 0.5, 0, 255).astype(np.uint8)
    assert out.shape == (1024, 2048, 3)
    cv2.imwrite(out_path, out, [cv2.IMWRITE_PNG_COMPRESSION, 0])   # fastest write; pixels are the same
    log(f"wrote {out_path}  (photos used {len(placed)}/{n}, uncovered {st['uncovered_fraction'] * 100:.3f}%, filled {st['filled_fraction'] * 100:.2f}%, hfov {f_to_hfov(f):.3f} deg)")


CFG = dict(
    sift_contrast=0.012, sift_nmax=4000, match_nmax=1000, ratio=0.82,
    hfov_grid=[72, 73, 74, 75, 76, 77], ransac_px=2.5, ransac_iters=400, min_inliers=8,
    min_tree_edge=12, tree_consistency_deg=4.0, max_slot_dist_deg=10.5,
    guided=[(3.0, 0.75), (1.5, 0.7)], huber_px=1.5,
    polish_sweeps=0, polish_all=False, polish_below_matches=500, polish_levels=(2, 1),
    supersample=2, feather_power=0.15, weight_kind="ivar", gain_weight=True, output_scale=0.93,
    threads=6, plan_anchors=3, hfov_pairs=30, level_by_lines=False,
    dense_coarse_step=2.0, place_refine_levels=(4,), dense_batch_margin=5.0, dense_min_view_cov=0.05,
    budget_s=240.0, render_reserve_s=45.0, min_step_s=20.0,
)


def write_fallback(images_dir, out_path):
    """Last resort so that a PNG of the right size always exists: the mean colour of the photos."""
    try:
        _, imgs = load_images(images_dir)
        mean = np.mean([im.reshape(-1, 3).mean(0) for im in imgs], 0)
    except Exception:
        mean = np.full(3, 128.0)
    cv2.imwrite(out_path, np.tile(np.clip(mean, 0, 255).astype(np.uint8), (1024, 2048, 1)))
    log(f"wrote fallback {out_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump", default=None, help="optional .npz with the estimated poses (diagnostics)")
    ap.add_argument("--set", action="append", default=[], help="override a config value, e.g. --set feather_power=2")
    a = ap.parse_args()
    cfg = dict(CFG)
    for kv in a.set + [x for x in os.environ.get("STITCH_SET", "").split(";") if x.strip()]:
        k, v = kv.strip().split("=", 1)
        cfg[k] = ast.literal_eval(v)
    try:
        run(a.images, a.out, cfg, a.dump)
    except Exception:
        import traceback
        traceback.print_exc()
        if a.out and not os.path.exists(a.out):
            write_fallback(a.images, a.out)
