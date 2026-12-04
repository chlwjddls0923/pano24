"""Loads the compiled native.c (LIB is None without it: the numpy code is used).
Build once per device:  python python/native.py --build     PANO_NATIVE=0 switches it off."""
import ctypes
import os
import sys
try:                                            # the plain SHA-1 module: hashlib would load OpenSSL first (0.004 s)
    from _sha1 import sha1 as _sha1
except ImportError:
    from hashlib import sha1 as _sha1

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "c", "native.c")
D, I = ctypes.c_double, ctypes.c_int
MACHINE = os.uname().machine if hasattr(os, "uname") else __import__("platform").machine()     # no os.uname on Windows


def lib_path():
    h = _sha1(open(SRC, "rb").read()).hexdigest()[:10]
    return os.path.join(os.path.dirname(HERE), "weights", "native", f"pano_{MACHINE}_{h}.so")


def build():
    import subprocess
    out = lib_path(); os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    subprocess.run([os.environ.get("CC", "cc"), "-O3", "-mcpu=native", "-fno-math-errno", "-fno-trapping-math", "-std=gnu11", "-shared", "-fPIC", "-pthread", SRC, "-o", tmp, "-lm"], check=True)
    with open(tmp, "rb+") as fh:
        os.fsync(fh.fileno()); digest = _sha1(fh.read()).hexdigest()
    with open(out + ".sha1", "w") as fh:
        fh.write(digest)
    os.replace(tmp, out)
    return out


def damaged(path):
    """True if the library differs from what was built (loading a damaged one can kill the process)."""
    try:
        return _sha1(open(path, "rb").read()).hexdigest() != open(path + ".sha1").read().strip()
    except OSError:
        return False                            # no library / no checksum: CDLL decides


def ptr(a):
    return ctypes.c_void_p(a.ctypes.data)


def _load():
    if os.environ.get("PANO_NATIVE", "1") == "0":
        return None
    try:
        path = lib_path()
        if damaged(path):
            return None
        L = ctypes.CDLL(path)
        P = ctypes.c_void_p
        L.best2.argtypes = [P, I, I] + [P] * 6; L.best2.restype = None
        L.ransac.argtypes = [P, P, I, D, D, D, D, P, P, I, P, P]
        L.ba.argtypes = [P] * 6 + [I, P, I, D, D, D, D, P, P, P]; L.ba.restype = D
        L.grid.argtypes = [P, I, D, I, I, P, P]; L.grid.restype = None
        L.guided.argtypes = [P, P, I, P, P, I, P, P, I, I, P, D, D, D, D, D, D, D, P, P]
        L.match_pairs.argtypes = [P, P, P, P, P, I, D, D, P, P, P, I]; L.match_pairs.restype = I
        L.prep_photo.argtypes = [P, P, P, P, P, I]; L.prep_photo.restype = None
        L.kth_pair.argtypes = [P, P, ctypes.c_long, ctypes.c_long, P, P]; L.kth_pair.restype = ctypes.c_long
        L.lsap.argtypes = [I, I, P, P]; L.lsap.restype = I
        L.to_u8.argtypes = [P, ctypes.c_long, D, P, I]; L.to_u8.restype = None
        L.png_size.argtypes = [I, I]; L.png_size.restype = ctypes.c_long
        L.png_rgb.argtypes = [P, I, I, D, P, I]; L.png_rgb.restype = ctypes.c_long
        L.pushpull_fill.argtypes = [P, P, I, I, D, P]; L.pushpull_fill.restype = I
        L.ratio_count.argtypes = [P, P, P, ctypes.c_long, D]; L.ratio_count.restype = ctypes.c_long
        L.ratio_fill.argtypes = [P, P, P, P, I, I, D, D, P]; L.ratio_fill.restype = I
        L.gain_sums.argtypes = [I, P, D, P, P, P, P, P, I, I, P, P, P, I]; L.gain_sums.restype = I
        L.guided_pairs.argtypes = [P] * 5 + [I, I, P, P, I, P] + [D] * 7 + [P, P, P, P, I]; L.guided_pairs.restype = None
        return L
    except Exception:
        return None


def linear_sum_assignment(cost):
    """scipy.optimize.linear_sum_assignment for a finite cost matrix: (row indices, column indices).  The C version
    (native.c lsap) follows the same algorithm and tie rule; without the library scipy itself is used."""
    import numpy as np
    C = np.ascontiguousarray(cost, np.float64)
    if LIB is None or C.ndim != 2 or not np.isfinite(C).all():
        from scipy.optimize import linear_sum_assignment as f
        return f(cost)
    nr, nc = C.shape
    if nr <= nc:
        c4r = np.empty(nr, np.int32)
        if LIB.lsap(nr, nc, ptr(C), ptr(c4r)):
            from scipy.optimize import linear_sum_assignment as f
            return f(cost)
        return np.arange(nr), c4r.astype(np.intp)
    Ct = np.ascontiguousarray(C.T)                      # more rows than columns: scipy solves the transposed problem
    r4c = np.empty(nc, np.int32)
    if LIB.lsap(nc, nr, ptr(Ct), ptr(r4c)):
        from scipy.optimize import linear_sum_assignment as f
        return f(cost)
    order = np.argsort(r4c, kind="stable")
    return r4c[order].astype(np.intp), order.astype(np.intp)


if __name__ == "__main__" and "--build" in sys.argv:
    print("built", build())
LIB = _load()
