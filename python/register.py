"""Feature matching, pairwise rotation RANSAC and rotation-only bundle adjustment."""
import numpy as np
import cv2
from geom import *
import native
from native import ptr


SIFT_BIAS = 0.25   # OpenCV SIFT reports keypoints 0.25 px too far right/down (2x up-sampled base image)


def extract_sift(gray_u8, contrast=0.012, nmax=6000, scale=1.0):
    sift = cv2.SIFT_create(nfeatures=nmax, contrastThreshold=contrast, edgeThreshold=12, sigma=1.6)
    if scale != 1.0:                        # experiment: features from a reduced photo
        gray_u8 = cv2.resize(gray_u8, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    kps, des = sift.detectAndCompute(gray_u8, None)
    if des is None or len(kps) == 0:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    order = np.argsort([-k.response for k in kps])          # strongest first (used for the first matching pass)
    kps = [kps[k] for k in order]; des = des[order]
    xy = np.array([k.pt for k in kps], np.float64) - SIFT_BIAS
    if scale != 1.0:
        xy = (xy + 0.5) / scale - 0.5
    des = des.astype(np.float32)
    des /= des.sum(1, keepdims=True) + 1e-7
    des = np.sqrt(des)                      # RootSIFT (unit L2 norm)
    return xy, des


def match_desc(d1, d2, ratio=0.82):
    """Mutual nearest neighbours that pass the ratio test in at least one direction."""
    if len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), int)
    S = d1 @ d2.T                           # cosine similarity; dist^2 = 2 - 2 S
    if native.LIB is not None:
        n, m = S.shape; S = np.ascontiguousarray(S)
        nn12 = np.empty(n, np.int32); best12 = np.empty(n, np.float32); sec12 = np.empty(n, np.float32)
        nn21 = np.empty(m, np.int32); best21 = np.empty(m, np.float32); sec21 = np.empty(m, np.float32)
        native.LIB.best2(ptr(S), n, m, ptr(nn12), ptr(best12), ptr(sec12), ptr(nn21), ptr(best21), ptr(sec21))
        return _ratio_test(nn12, best12, sec12, nn21, best21, sec21, ratio)
    i1 = np.arange(len(d1))
    nn12 = S.argmax(1)
    best12 = S[i1, nn12]
    S[i1, nn12] = -1; sec12 = S.max(1); S[i1, nn12] = best12        # second best without copying S
    i2 = np.arange(len(d2))
    nn21 = S.argmax(0)
    best21 = S[nn21, i2]
    S[nn21, i2] = -1; sec21 = S.max(0)
    return _ratio_test(nn12, best12, sec12, nn21, best21, sec21, ratio)


_NO_MATCH = np.zeros((0, 2), np.int32)
DESC_SCALE = 512         # uint8 descriptors: RootSIFT x 512 (its largest values are near 0.4)


def quantize_desc(des):
    return np.clip(np.rint(des * DESC_SCALE), 0, 255).astype(np.uint8)


def match_pairs(du8, pairs, kk, ratio=0.82, threads=6):
    """match_desc for many pairs in one C call, on uint8 descriptors (see native.c).  du8: per photo an (n, 128)
    uint8 array, strongest feature first; the first kk rows of every photo are used.  Returns one (k, 2) index
    array per pair, or None if the library cannot do it (the caller then uses match_desc)."""
    if native.LIB is None or not len(pairs):
        return None
    cnt = np.array([min(len(d), kk) for d in du8], np.int32)
    off = np.zeros(len(du8), np.int32); off[1:] = np.cumsum(cnt)[:-1]
    desc = np.ascontiguousarray(np.concatenate([d[:c] for d, c in zip(du8, cnt)]), np.uint8)
    pi = np.array([p[0] for p in pairs], np.int32); pj = np.array([p[1] for p in pairs], np.int32)
    cap = np.minimum(cnt[pi], cnt[pj])
    out_off = np.zeros(len(pairs), np.int32); out_off[1:] = np.cumsum(cap)[:-1]
    out = np.zeros((max(int(cap.sum()), 1), 2), np.int32); out_n = np.zeros(len(pairs), np.int32)
    if native.LIB.match_pairs(ptr(desc), ptr(off), ptr(cnt), ptr(pi), ptr(pj), len(pairs), float(ratio), float(DESC_SCALE) ** 2,
                              ptr(out_off), ptr(out), ptr(out_n), int(threads)):
        return None
    return [out[o:o + k] if k else _NO_MATCH for o, k in zip(out_off.tolist(), out_n.tolist())]


def match_u8_reference(a, b, ratio=0.82):
    """The arithmetic of native.c match_one in numpy (for the tests)."""
    if len(a) < 2 or len(b) < 2:
        return np.zeros((0, 2), int)
    S = a.astype(np.int64) @ b.astype(np.int64).T
    i1 = np.arange(len(a)); i2 = np.arange(len(b))
    nn12 = S.argmax(1); best12 = S[i1, nn12]
    T = S.copy(); T[i1, nn12] = -1; sec12 = T.max(1)
    nn21 = S.argmax(0); best21 = S[nn21, i2]
    T = S.copy(); T[nn21, i2] = -1; sec21 = T.max(0)
    dist = lambda s: np.sqrt(np.maximum(2 - 2 * (s / float(DESC_SCALE) ** 2), 1e-12))
    r12 = dist(best12) / dist(sec12); r21 = dist(best21) / dist(sec21)
    ok = (nn21[nn12] == i1) & ((r12 < ratio) | (r21[nn12] < ratio))
    return np.stack([i1[ok], nn12[ok]], 1)


def _ratio_test(nn12, best12, sec12, nn21, best21, sec21, ratio):
    i1 = np.arange(len(nn12))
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

    def cross(u, v):                        # same arithmetic as np.cross, without its axis shuffling
        return np.stack([u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1], u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2],
                         u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]], 1)

    def frame(u, v):
        e2 = cross(u, v); e2 /= np.linalg.norm(e2, axis=1, keepdims=True) + 1e-12
        e3 = cross(u, e2)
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


_RIDX = {}
RANSAC_THREADS = 6
_RPOOL = []


def _ransac_pool():
    if not _RPOOL:
        from concurrent.futures import ThreadPoolExecutor
        _RPOOL.append(ThreadPoolExecutor(RANSAC_THREADS))
    return _RPOOL[0]


def _ransac_indices(n, iters):
    """The random pairs drawn by ransac_rotation (its generator is seeded with 0 on every call)."""
    if (n, iters) not in _RIDX:
        rng = np.random.default_rng(0)
        _RIDX[(n, iters)] = (rng.integers(0, n, iters), rng.integers(0, n, iters))
    return _RIDX[(n, iters)]


def ransac_rotation_batch(jobs, iters=600, max_elems=2.5e6):
    """ransac_rotation for many jobs at once.  jobs: [(xy_i (N,2), xy_j (N,2), f, thr_rad), ...] in pixels.
    Jobs of similar size are padded to one length and go through one set of numpy calls: the one-job
    version spends most of its time in the overhead of ~500 small calls per job.  Same hypotheses,
    same selection (first best), same three refits.  Returns [(R, inlier mask), ...]."""
    if native.LIB is not None:
        out = []; todo = []
        for x1, x2, f, thr in jobs:
            n = len(x1); R = np.eye(3); inl = np.zeros(n, np.uint8)
            if n >= 3:
                I1, I2 = _ransac_indices(n, iters)
                todo.append((np.ascontiguousarray(x1, np.float64), np.ascontiguousarray(x2, np.float64), n, float(f), float(thr), I1, I2, R, inl))
            out.append((R, inl))

        def work(part):                         # the C call releases the interpreter lock: the jobs are independent
            for x1, x2, n, f, thr, I1, I2, R, inl in part:
                native.LIB.ransac(ptr(x1), ptr(x2), n, f, CX, CY, thr, ptr(I1), ptr(I2), iters, ptr(R), ptr(inl))
        T = RANSAC_THREADS if len(todo) >= 4 * RANSAC_THREADS else 1
        if T > 1:
            todo.sort(key=lambda a: -a[2])      # the long jobs spread evenly over the threads
            list(_ransac_pool().map(work, [todo[t::T] for t in range(T)]))
        else:
            work(todo)
        return [(R, inl.astype(bool)) for R, inl in out]
    out = [None] * len(jobs)
    order = sorted(range(len(jobs)), key=lambda q: len(jobs[q][0]))
    pos = 0
    while pos < len(order):
        n0 = len(jobs[order[pos]][0])
        if n0 < 3:
            out[order[pos]] = (np.eye(3), np.zeros(n0, bool)); pos += 1
            continue
        end = pos + 1
        while end < len(order) and (end - pos + 1) * iters * len(jobs[order[end]][0]) <= max_elems:
            end += 1
        ids = order[pos:end]; pos = end
        P = len(ids); N = len(jobs[ids[-1]][0])                 # sorted by size: the last job is the longest
        X1 = np.zeros((P, N, 2)); X2 = np.zeros((P, N, 2)); valid = np.zeros((P, N), bool)
        I1 = np.zeros((P, iters), np.intp); I2 = np.zeros((P, iters), np.intp)
        f = np.empty(P); thr = np.empty(P)
        for q_, q in enumerate(ids):
            x1, x2, f[q_], thr[q_] = jobs[q]
            n = len(x1)
            X1[q_, :n] = x1; X2[q_, :n] = x2; valid[q_, :n] = True
            I1[q_], I2[q_] = _ransac_indices(n, iters)

        def bearing(X):
            d = np.empty((P, N, 3))
            d[..., 0] = (X[..., 0] - CX) / f[:, None]
            d[..., 1] = -(X[..., 1] - CY) / f[:, None]
            d[..., 2] = 1.0
            d /= np.linalg.norm(d, axis=2, keepdims=True)
            d[~valid] = 0.0                                     # padding can never be an inlier
            return d
        A = bearing(X1); B = bearing(X2)
        rows = np.arange(P)[:, None]
        a1, a2, b1, b2 = A[rows, I1], A[rows, I2], B[rows, I1], B[rows, I2]         # (P,K,3)
        ca = (a1 * a2).sum(2); cb = (b1 * b2).sum(2)
        good = (I1 != I2) & (np.abs(np.arccos(np.clip(ca, -1, 1)) - np.arccos(np.clip(cb, -1, 1))) < 2 * thr[:, None]) \
            & (ca < np.cos(np.radians(3.0)))

        def cross(u, v):
            return np.stack([u[..., 1] * v[..., 2] - u[..., 2] * v[..., 1], u[..., 2] * v[..., 0] - u[..., 0] * v[..., 2],
                             u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]], -1)

        def frame(u, v):
            e2 = cross(u, v); e2 /= np.linalg.norm(e2, axis=2, keepdims=True) + 1e-12
            return np.stack([u, e2, cross(u, e2)], 3)           # columns
        Rs = frame(b1, b2) @ np.swapaxes(frame(a1, a2), 2, 3)   # (P,K,3,3)
        cos_thr = np.cos(thr)
        dots = Rs.reshape(P, iters, 9) @ (B[:, :, :, None] * A[:, :, None, :]).reshape(P, N, 9).transpose(0, 2, 1)   # (P,K,N)
        cnt = (dots > cos_thr[:, None, None]).sum(2)
        cnt[~good] = -1
        k = cnt.argmax(1)
        has = good.any(1)
        pr = np.arange(P)
        inl = dots[pr, k] > cos_thr[:, None]
        R = Rs[pr, k]
        active = has.copy()
        for _ in range(3):                                      # local refinement on the consensus set
            active &= inl.sum(1) >= 3
            if not active.any():
                break
            M = np.einsum("pn,pni,pnj->pij", inl[active].astype(float), B[active], A[active])
            U, _, Vt = np.linalg.svd(M)
            Rn = U @ Vt
            neg = np.linalg.det(Rn) < 0
            if neg.any():
                U[neg, :, -1] *= -1
                Rn[neg] = U[neg] @ Vt[neg]
            R[active] = Rn
            inl[active] = np.einsum("pij,pnj,pni->pn", Rn, A[active], B[active]) > cos_thr[active, None]
        for q_, q in enumerate(ids):
            n = len(jobs[q][0])
            out[q] = (R[q_], inl[q_, :n].copy()) if has[q_] else (np.eye(3), np.zeros(n, bool))
    return out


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
    obs = [o for o in obs if len(o[2])]
    # matches of one photo pair are stored together: sum their blocks first, then scatter one block per pair
    seg = np.cumsum([0] + [len(o[2]) for o in obs])[:-1]
    Is = np.array([o[0] for o in obs]); Js = np.array([o[1] for o in obs])
    ssum = lambda X: np.add.reduceat(X, seg, axis=0)
    I_ = np.concatenate([np.full(len(o[2]), o[0]) for o in obs])
    J_ = np.concatenate([np.full(len(o[2]), o[1]) for o in obs])
    P = np.concatenate([o[2] for o in obs]); Q = np.concatenate([o[3] for o in obs])
    Wt = np.concatenate([np.full(len(o[2]), o[4]) for o in obs])
    K = len(P)
    lam = 1e-3
    npar = 3 * n + 1

    if native.LIB is not None and prior is None:
        return _bundle_adjust_native(R, f, P, Q, Wt, np.append(seg, K).astype(np.int32), Is.astype(np.int32), Js.astype(np.int32),
                                     fix, iters, huber_px, optimise_f)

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
        sij = ssum(JiT_Jj)
        np.add.at(Hb, (Is, Is), ssum(JiT_Ji)); np.add.at(Hb, (Js, Js), ssum(JjT_Jj))
        np.add.at(Hb, (Is, Js), sij); np.add.at(Hb, (Js, Is), np.transpose(sij, (0, 2, 1)))
        np.add.at(gb, Is, ssum(gi)); np.add.at(gb, Js, ssum(gj))
        np.add.at(hf, Is, ssum(hif)); np.add.at(hf, Js, ssum(hjf))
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


def _bundle_adjust_native(R, f, P, Q, Wt, seg, Is, Js, fix, iters, hub, optimise_f):
    """The Levenberg-Marquardt loop of bundle_adjust with the sums over all matches done in C."""
    n = len(R); npar = 3 * n + 1; lam = 1e-3
    P, Q, Wt = (np.ascontiguousarray(x, np.float64) for x in (P, Q, Wt))
    e = np.empty(len(P))

    def ev(R, f, normal=False, err=False):
        R = np.ascontiguousarray(R, np.float64)
        H = np.zeros((npar, npar)) if normal else None; g = np.zeros(npar) if normal else None
        c = native.LIB.ba(ptr(P), ptr(Q), ptr(Wt), ptr(seg), ptr(Is), ptr(Js), len(Is), ptr(R), n, f, CX, CY, hub,
                          ptr(H) if normal else None, ptr(g) if normal else None, ptr(e) if err else None)
        return c, H, g
    free = np.ones(npar, bool)
    if fix is not None:
        free[3 * fix:3 * fix + 3] = False
    if not optimise_f:
        free[-1] = False
    ix = np.ix_(free, free)
    cost = ev(R, f)[0]
    for it in range(iters):
        _, H, g = ev(R, f, normal=True)
        Hf = H[ix]; gf = g[free]; ok = False; rel = 0.0
        for _try in range(8):
            Hs = Hf.copy()
            Hs[np.diag_indices_from(Hs)] *= (1 + lam)
            Hs[np.diag_indices_from(Hs)] += 1e-9
            try:
                dx = np.zeros(npar); dx[free] = -np.linalg.solve(Hs, gf)
            except np.linalg.LinAlgError:
                lam *= 10; continue
            R2 = expm(dx[:3 * n].reshape(n, 3)) @ R; f2 = float(f * np.exp(dx[-1]))
            c2 = ev(R2, f2)[0]
            if c2 < cost:
                rel = (cost - c2) / max(cost, 1e-12)
                R, f, cost = R2, f2, c2; lam = max(lam / 5, 1e-7); ok = True
                break
            lam *= 10
        if not ok or rel < 1e-7:
            break
    ev(R, f, err=True)
    return R, f, e
