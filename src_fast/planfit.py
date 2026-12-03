"""Fit the known 24-shot capture plan to estimated rotations (slot assignment + gravity/yaw frame)."""
import numpy as np
from geom import *

PLAN = capture_plan()
R_NOM = np.array([pose_to_R(y, p) for (y, p) in PLAN])          # (24,3,3)
POLE = np.array([abs(p) == 90 for (_, p) in PLAN])


def ypr_from_R(R):
    """Inverse of pose_to_R: R = Ry(yaw) Rx(pitch) Rz(roll) -> degrees."""
    z = R[:, 2]                                   # optical axis in world
    pitch = np.degrees(np.arcsin(np.clip(z[1], -1, 1)))
    yaw = np.degrees(np.arctan2(z[0], z[2]))
    Rr = (rot_y(np.radians(yaw)) @ rot_x(np.radians(pitch))).T @ R
    roll = np.degrees(np.arctan2(Rr[1, 0], Rr[0, 0]))
    return yaw, pitch, roll


def slot_distance(Rp):
    """Rp: (m,3,3) rotations in the plan frame -> (m,24) distance in degrees to every slot."""
    m = len(Rp)
    D = np.zeros((m, 24))
    for s in range(24):
        if POLE[s]:
            ax = Rp[:, 1, 2] * np.sign(PLAN[s][1])            # y component of optical axis
            D[:, s] = np.degrees(np.arccos(np.clip(ax, -1, 1)))
        else:
            Rel = np.einsum("ji,mjk->mik", R_NOM[s], Rp)       # R_nom^T R
            tr = np.clip((np.trace(Rel, axis1=1, axis2=2) - 1) / 2, -1, 1)
            D[:, s] = np.degrees(np.arccos(tr))
    return D


def fit_plan(R_est, idx, cap=12.0, G0=None, max_anchors=None, keep_starts=6):
    """R_est: (n,3,3); idx: indices of images that have a pose.
    Returns G (plan <- est frame), dict image->slot, per-image distance (deg).
    G0: a previous solution; only that start is refined instead of trying every (photo, slot) start."""
    idx = list(idx)
    from scipy.optimize import linear_sum_assignment   # imported in the background by stitch.py
    Rs = R_est[idx]
    best = None
    # any correctly posed photo, tried in every non-pole slot, yields the right frame; a few anchors suffice
    anchors = range(len(idx)) if max_anchors is None else np.linspace(0, len(idx) - 1, min(max_anchors, len(idx))).astype(int)
    starts = [G0] if G0 is not None else [R_NOM[s] @ Rs[a].T for a in anchors for s in range(24) if not POLE[s]]
    if keep_starts and len(starts) > keep_starts:
        # a wrong start costs several times more than a right one already before any refinement:
        # rank the starts by that cost and refine only the best few (kept in their original order)
        c0 = []
        for G in starts:
            C = np.minimum(slot_distance(np.einsum("ij,mjk->mik", G, Rs)), cap) ** 2
            r, c = linear_sum_assignment(C)
            c0.append(C[r, c].sum())
        starts = [starts[k] for k in sorted(np.argsort(c0, kind="stable")[:keep_starts])]
    for G in starts:
        for _ in range(6):
            Rp = np.einsum("ij,mjk->mik", G, Rs)
            D = slot_distance(Rp)
            C = np.minimum(D, cap) ** 2
            r, c = linear_sum_assignment(C)
            cost = C[r, c].sum()
            M = np.zeros((3, 3))
            for ri, ci in zip(r, c):
                if POLE[ci]:
                    continue
                if D[ri, ci] < cap:
                    M += R_NOM[ci] @ Rs[ri].T
            if np.abs(M).sum() == 0:
                break
            G_new = proj_so3(M)
            if rot_angle_deg(G_new @ G.T) < 1e-4:
                G = G_new; break
            G = G_new
        Rp = np.einsum("ij,mjk->mik", G, Rs)
        D = slot_distance(Rp)
        C = np.minimum(D, cap) ** 2
        r, c = linear_sum_assignment(C)
        cost = C[r, c].sum()
        if best is None or cost < best[0] - 1e-9:
            best = (cost, G, dict(zip([idx[k] for k in r], c)), {idx[k]: D[k, cc] for k, cc in zip(r, c)})
    return best[1], best[2], best[3], best[0]


def level_by_verticals(grays, Rp, f, min_len=30.0, max_corr_deg=3.0, min_lines=30):
    """Refine the up direction with vertical lines (door frames, wall corners): the great circle of a
    vertical line segment passes through the zenith, so its normal n is perpendicular to 'up'.
    grays: uint8 photos; Rp: (n,3,3) cam->world rotations in the plan frame (up ~ +y).
    Returns (R_fix, info): R_fix rotates the frame so that the estimated up becomes +y."""
    import cv2
    lsd = cv2.createLineSegmentDetector()
    N, W = [], []
    for g, R in zip(grays, Rp):
        segs = lsd.detect(g)[0]
        if segs is None:
            continue
        s = segs.reshape(-1, 4).astype(np.float64)
        ln = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
        s, ln = s[ln >= min_len], ln[ln >= min_len]
        if len(s) == 0:
            continue
        w1 = pix_to_bearing(s[:, :2], f) @ R.T
        w2 = pix_to_bearing(s[:, 2:], f) @ R.T
        n = np.cross(w1, w2)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        N.append(n); W.append(ln)
    if not N:
        return np.eye(3), {"lines": 0, "corr_deg": 0.0, "used": False}
    N = np.concatenate(N); W = np.concatenate(W)
    u = np.array([0.0, 1.0, 0.0])
    keep = None
    for thr in (6.0, 3.0, 1.5, 1.0):
        keep = np.abs(N @ u) < np.sin(np.radians(thr))
        if keep.sum() < min_lines:
            break
        M = (N[keep] * W[keep, None]).T @ N[keep]
        u = np.linalg.eigh(M)[1][:, 0]
        u = u if u[1] > 0 else -u
    nl = int(keep.sum()) if keep is not None else 0
    corr = float(np.degrees(np.arccos(np.clip(u[1], -1, 1))))
    if nl < min_lines or corr > max_corr_deg:
        return np.eye(3), {"lines": nl, "corr_deg": corr, "used": False}
    axis = np.cross(u, [0.0, 1.0, 0.0])
    s_ = np.linalg.norm(axis)
    if s_ < 1e-12:
        return np.eye(3), {"lines": nl, "corr_deg": 0.0, "used": True}
    R_fix = expm(axis / s_ * np.arcsin(min(s_, 1.0)))
    return R_fix, {"lines": nl, "corr_deg": corr, "used": True}
