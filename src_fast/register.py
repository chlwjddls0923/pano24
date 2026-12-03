"""Feature matching, pairwise rotation RANSAC and rotation-only bundle adjustment."""
import numpy as np
import cv2
from geom import *


SIFT_BIAS = 0.25   # OpenCV SIFT reports keypoints 0.25 px too far right/down (2x up-sampled base image)


def extract_sift(gray_u8, contrast=0.012, nmax=6000):
    sift = cv2.SIFT_create(nfeatures=nmax, contrastThreshold=contrast, edgeThreshold=12, sigma=1.6)
    kps, des = sift.detectAndCompute(gray_u8, None)
    if des is None or len(kps) == 0:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    order = np.argsort([-k.response for k in kps])          # strongest first (used for the first matching pass)
    kps = [kps[k] for k in order]; des = des[order]
    xy = np.array([k.pt for k in kps], np.float64) - SIFT_BIAS
    des = des.astype(np.float32)
    des /= des.sum(1, keepdims=True) + 1e-7
    des = np.sqrt(des)                      # RootSIFT (unit L2 norm)
    return xy, des


def match_desc(d1, d2, ratio=0.82):
    """Mutual nearest neighbours that pass the ratio test in at least one direction."""
    if len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), int)
    S = d1 @ d2.T                           # cosine similarity; dist^2 = 2 - 2 S
    i1 = np.arange(len(d1))
    nn12 = S.argmax(1)
    best12 = S[i1, nn12]
    S2 = S.copy(); S2[i1, nn12] = -1
    sec12 = S2.max(1)
    nn21 = S.argmax(0)
    best21 = S[nn21, np.arange(len(d2))]
    S2 = S.copy(); S2[nn21, np.arange(len(d2))] = -1
    sec21 = S2.max(0)
    dist = lambda s: np.sqrt(np.maximum(2 - 2 * s, 1e-12))
    r12 = dist(best12) / dist(sec12)
    r21 = dist(best21) / dist(sec21)
    mutual = nn21[nn12] == i1
    ok = mutual & ((r12 < ratio) | (r21[nn12] < ratio))
    return np.stack([i1[ok], nn12[ok]], 1)


def kabsch(a, b, w=None):
    """Rotation R minimising sum w |R a - b|^2 for unit vectors a, b (N,3)."""
    if w is None:
        M = b.T @ a
    else:
        M = (b * w[:, None]).T @ a
    return proj_so3(M)


def ransac_rotation(a, b, thr_rad, iters=600, rng=None):
    """a, b: (N,3) unit bearings in cameras i, j.  Finds R with b ~ R a.  Returns R, inlier mask."""
    n = len(a)
    if n < 3:
        return np.eye(3), np.zeros(n, bool)
    rng = rng or np.random.default_rng(0)
    i1 = rng.integers(0, n, iters); i2 = rng.integers(0, n, iters)
    keep = i1 != i2
    i1, i2 = i1[keep], i2[keep]
    a1, a2, b1, b2 = a[i1], a[i2], b[i1], b[i2]
    # the two rays must subtend the same angle in both cameras and be well separated
    ca = (a1 * a2).sum(1); cb = (b1 * b2).sum(1)
    good = (np.abs(np.arccos(np.clip(ca, -1, 1)) - np.arccos(np.clip(cb, -1, 1))) < 2 * thr_rad) & (ca < np.cos(np.radians(3.0)))
    if good.sum() == 0:
        return np.eye(3), np.zeros(n, bool)
    a1, a2, b1, b2 = a1[good], a2[good], b1[good], b2[good]

    def frame(u, v):
        e2 = np.cross(u, v); e2 /= np.linalg.norm(e2, axis=1, keepdims=True) + 1e-12
        e3 = np.cross(u, e2)
        return np.stack([u, e2, e3], 2)     # columns
    Rs = frame(b1, b2) @ np.transpose(frame(a1, a2), (0, 2, 1))     # (K,3,3)
    cos_thr = np.cos(thr_rad)
    dots = Rs.reshape(-1, 9) @ (b[:, :, None] * a[:, None, :]).reshape(-1, 9).T   # b_n . (R_k a_n), one BLAS call
    cnt = (dots > cos_thr).sum(1)
    k = int(cnt.argmax())
    inl = dots[k] > cos_thr
    R = Rs[k]
    for _ in range(3):                      # local refinement on the consensus set
        if inl.sum() < 3:
            break
        R = kabsch(a[inl], b[inl])
        inl = (np.einsum("ij,nj,ni->n", R, a, b)) > cos_thr
    return R, inl


class Matches:
    """All putative matches between image pairs (pixel coordinates)."""
    def __init__(self):
        self.pairs = {}      # (i,j) i<j -> (xy_i (N,2), xy_j (N,2))


def bundle_adjust(R, f, obs, fix=0, iters=30, huber_px=1.5, optimise_f=True, verbose=False, prior=None):
    """Rotation-only bundle adjustment with one shared focal length.
    R: dict/list of cam->world rotations (n,3,3);  obs: list of (i, j, xy_i, xy_j, weight).
    Minimises the angular distance of matched rays (reported in pixels = angle * f).
    prior: optional (R0 (n,3,3), sigma_rad (n,)) pulling each rotation to R0."""
    R = np.array(R, float)
    n = len(R)
    I_ = np.concatenate([np.full(len(o[2]), o[0]) for o in obs])
    J_ = np.concatenate([np.full(len(o[2]), o[1]) for o in obs])
    P = np.concatenate([o[2] for o in obs]); Q = np.concatenate([o[3] for o in obs])
    Wt = np.concatenate([np.full(len(o[2]), o[4]) for o in obs])
    K = len(P)
    lam = 1e-3
    npar = 3 * n + 1

    def resid(R, f):
        a = pix_to_bearing(P, f); b = pix_to_bearing(Q, f)
        wa = np.einsum("nij,nj->ni", R[I_], a); wb = np.einsum("nij,nj->ni", R[J_], b)
        return a, b, wa, wb, wa - wb

    def cost_of(r, f):
        e = np.linalg.norm(r, axis=1) * f
        c = np.where(e < huber_px, 0.5 * e ** 2, huber_px * (e - 0.5 * huber_px))
        return float((Wt * c).sum())

    def prior_terms(R):
        if prior is None:
            return None
        R0, sig = prior
        d = np.array([logm(R[i] @ R0[i].T) for i in range(n)])        # world-frame error
        return d, 1.0 / sig

    a, b, wa, wb, r = resid(R, f)
    cost = cost_of(r, f)
    pt = prior_terms(R)
    if pt is not None:
        cost += 0.5 * float(((pt[0] * pt[1][:, None] * f) ** 2).sum())
    for it in range(iters):
        e = np.linalg.norm(r, axis=1) * f
        w = Wt * np.where(e < huber_px, 1.0, huber_px / np.maximum(e, 1e-12))
        sw = np.sqrt(w) * f
        # Jacobian blocks
        def skew(v):
            S = np.zeros((len(v), 3, 3))
            S[:, 0, 1], S[:, 0, 2] = -v[:, 2], v[:, 1]
            S[:, 1, 0], S[:, 1, 2] = v[:, 2], -v[:, 0]
            S[:, 2, 0], S[:, 2, 1] = -v[:, 1], v[:, 0]
            return S
        Ji = -skew(wa) * sw[:, None, None]
        Jj = skew(wb) * sw[:, None, None]

        def dbear(xy, bear):
            nvec = np.stack([(xy[:, 0] - CX) / f, -(xy[:, 1] - CY) / f, np.ones(len(xy))], 1)
            nn = np.linalg.norm(nvec, axis=1, keepdims=True)
            dn = np.stack([-nvec[:, 0], -nvec[:, 1], np.zeros(len(xy))], 1)
            return (dn - bear * (bear * dn).sum(1, keepdims=True)) / nn
        Jf = (np.einsum("nij,nj->ni", R[I_], dbear(P, a)) - np.einsum("nij,nj->ni", R[J_], dbear(Q, b))) * sw[:, None]
        rw = r * sw[:, None]
        H = np.zeros((npar, npar)); g = np.zeros(npar)
        # accumulate normal equations
        JiT_Ji = np.einsum("nki,nkj->nij", Ji, Ji); JjT_Jj = np.einsum("nki,nkj->nij", Jj, Jj)
        JiT_Jj = np.einsum("nki,nkj->nij", Ji, Jj)
        gi = np.einsum("nki,nk->ni", Ji, rw); gj = np.einsum("nki,nk->ni", Jj, rw)
        hif = np.einsum("nki,nk->ni", Ji, Jf); hjf = np.einsum("nki,nk->ni", Jj, Jf)
        Hb = np.zeros((n, n, 3, 3)); gb = np.zeros((n, 3)); hf = np.zeros((n, 3))
        np.add.at(Hb, (I_, I_), JiT_Ji); np.add.at(Hb, (J_, J_), JjT_Jj)
        np.add.at(Hb, (I_, J_), JiT_Jj); np.add.at(Hb, (J_, I_), np.transpose(JiT_Jj, (0, 2, 1)))
        np.add.at(gb, I_, gi); np.add.at(gb, J_, gj)
        np.add.at(hf, I_, hif); np.add.at(hf, J_, hjf)
        H[:3 * n, :3 * n] = Hb.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        g[:3 * n] = gb.ravel()
        H[:3 * n, -1] = hf.ravel(); H[-1, :3 * n] = hf.ravel()
        H[-1, -1] = (Jf * Jf).sum(); g[-1] = (Jf * rw).sum()
        if pt is not None:
            d, isg = pt
            for i in range(n):
                wgt = (isg[i] * f) ** 2
                H[3 * i:3 * i + 3, 3 * i:3 * i + 3] += wgt * np.eye(3)
                g[3 * i:3 * i + 3] += wgt * d[i]
        free = np.ones(npar, bool)
        if fix is not None:
            free[3 * fix:3 * fix + 3] = False
        if not optimise_f:
            free[-1] = False
        ok = False
        for _try in range(8):
            Hs = H[np.ix_(free, free)].copy()
            Hs[np.diag_indices_from(Hs)] *= (1 + lam)
            Hs[np.diag_indices_from(Hs)] += 1e-9
            try:
                dx = np.zeros(npar); dx[free] = -np.linalg.solve(Hs, g[free])
            except np.linalg.LinAlgError:
                lam *= 10; continue
            R_new = np.einsum("nij,njk->nik", expm(dx[:3 * n].reshape(n, 3)), R)
            f_new = f * np.exp(dx[-1])
            a2, b2, wa2, wb2, r2 = resid(R_new, f_new)
            c2 = cost_of(r2, f_new)
            pt2 = prior_terms(R_new)
            if pt2 is not None:
                c2 += 0.5 * float(((pt2[0] * pt2[1][:, None] * f_new) ** 2).sum())
            if c2 < cost:
                R, f, a, b, wa, wb, r, pt = R_new, f_new, a2, b2, wa2, wb2, r2, pt2
                rel = (cost - c2) / max(cost, 1e-12)
                cost = c2; lam = max(lam / 5, 1e-7); ok = True
                break
            lam *= 10
        if verbose:
            print(f"  BA it {it}: cost {cost:.2f} f {f:.2f} lam {lam:.1e}")
        if not ok or rel < 1e-7:
            break
    e = np.linalg.norm(r, axis=1) * f
    return R, f, e
