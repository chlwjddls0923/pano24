"""Loads the compiled native.c (LIB is None without it: the numpy code is used).
Build once per device:  python python/native.py --build     PANO_NATIVE=0 switches it off."""
import ctypes
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "c", "native.c")
D, I = ctypes.c_double, ctypes.c_int


def lib_path():
    h = hashlib.sha1(open(SRC, "rb").read()).hexdigest()[:10]
    return os.path.join(os.path.dirname(HERE), "weights", "native", f"pano_{os.uname().machine}_{h}.so")


def build():
    import subprocess
    out = lib_path(); os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    subprocess.run([os.environ.get("CC", "cc"), "-O3", "-mcpu=native", "-fno-math-errno", "-fno-trapping-math", "-std=gnu11", "-shared", "-fPIC", "-pthread", SRC, "-o", tmp, "-lm"], check=True)
    with open(tmp, "rb+") as fh:
        os.fsync(fh.fileno()); digest = hashlib.sha1(fh.read()).hexdigest()
    with open(out + ".sha1", "w") as fh:
        fh.write(digest)
    os.replace(tmp, out)
    return out


def damaged(path):
    """True if the library differs from what was built (loading a damaged one can kill the process)."""
    try:
        return hashlib.sha1(open(path, "rb").read()).hexdigest() != open(path + ".sha1").read().strip()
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
        L.to_u8.argtypes = [P, ctypes.c_long, D, P, I]; L.to_u8.restype = None
        L.pushpull_fill.argtypes = [P, P, I, I, D, P]; L.pushpull_fill.restype = I
        L.ratio_count.argtypes = [P, P, P, ctypes.c_long, D]; L.ratio_count.restype = ctypes.c_long
        L.ratio_fill.argtypes = [P, P, P, P, I, I, D, D, P]; L.ratio_fill.restype = I
        L.gain_sums.argtypes = [I, P, D, P, P, P, P, P, I, I, P, P, P, I]; L.gain_sums.restype = I
        L.guided_pairs.argtypes = [P] * 5 + [I, I, P, P, I, P] + [D] * 7 + [P, P, P, P, I]; L.guided_pairs.restype = None
        return L
    except Exception:
        return None


if __name__ == "__main__" and "--build" in sys.argv:
    print("built", build())
LIB = _load()
