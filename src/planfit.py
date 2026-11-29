"""Fit the known 24-shot capture plan to estimated rotations (slot assignment + gravity/yaw frame)."""
import numpy as np
from scipy.optimize import linear_sum_assignment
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


def fit_plan(R_est, idx, cap=12.0, G0=None, max_anchors=None):
    """R_est: (n,3,3); idx: indices of images that have a pose.
    Returns G (plan <- est frame), dict image->slot, per-image distance (deg).
    G0: a previous solution; only that start is refined instead of trying every (photo, slot) start."""
    idx = list(idx)
    Rs = R_est[idx]
    best = None
    # any correctly posed photo, tried in every non-pole slot, yields the right frame; a few anchors suffice
    anchors = range(len(idx)) if max_anchors is None else np.linspace(0, len(idx) - 1, min(max_anchors, len(idx))).astype(int)
    starts = [G0] if G0 is not None else [R_NOM[s] @ Rs[a].T for a in anchors for s in range(24) if not POLE[s]]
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
