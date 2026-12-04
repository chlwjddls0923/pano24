"""Keeps freed memory inside the process (glibc): imported first by the entry points.

SIFT and the blending steps allocate and free hundreds of megabytes per photo.  By default glibc hands such
blocks back to the system at once, so every new block is mapped and zeroed again page by page (about 160,000
page faults a run on the Jetson, a third of them avoidable kernel time).  With these three settings the heap
keeps the memory and reuses it (about 12,000 faults).  Not glibc (macOS) or PANO_MALLOC=0: nothing happens."""
import os

APPLIED = {}


def apply():
    if os.environ.get("PANO_MALLOC", "1") == "0" or APPLIED:
        return APPLIED
    try:
        import ctypes
        libc = ctypes.CDLL(None)
        m = libc.mallopt
        m.argtypes = [ctypes.c_int, ctypes.c_int]; m.restype = ctypes.c_int
        # M_TRIM_THRESHOLD = -1, M_TOP_PAD = -2, M_MMAP_THRESHOLD = -3
        for name, key, val in (("trim_threshold", -1, 2 ** 31 - 1), ("top_pad", -2, int(os.environ.get("PANO_MALLOC_PAD_MB", "128")) << 20),
                               ("mmap_threshold", -3, int(os.environ.get("PANO_MALLOC_MMAP_MB", "32")) << 20)):
            APPLIED[name] = bool(m(key, val))
    except Exception as e:                      # only a saving of time
        APPLIED["error"] = repr(e)
    return APPLIED


apply()
if os.environ.get("PANO_GC", "0") == "0":
    # the run lasts a few seconds and builds no reference cycles worth collecting: the collector only costs time
    # (measured on the Jetson: about 0.015 s a run).  PANO_GC=1 leaves it on.
    import gc
    gc.disable()
