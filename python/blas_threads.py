"""BLAS thread limits, with or without the threadpoolctl package.

With the compiled C library (native.py) the heavy matrix work is no longer done by BLAS, so BLAS is simply kept
at one thread for the whole run: importing threadpoolctl and switching the limit cost more than they saved
(measured on the Jetson: about 0.06 s a run).  Without the C library, threadpoolctl limits BLAS to one thread
only inside our own thread pools; without that package too, one thread for the whole run.
All this has to be decided before numpy is imported, so the entry points import this module early."""
import contextlib
import os
import sys


def _single():
    if "numpy" not in sys.modules:
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    @contextlib.contextmanager
    def limits(limits=None, user_api=None):
        yield
    return limits


MODE = "one thread"
try:
    import native
    if native.LIB is None or os.environ.get("PANO_BLAS_POOL") == "1":
        raise ImportError
    threadpool_limits = _single()
except ImportError:
    try:
        from threadpoolctl import threadpool_limits
        MODE = "threadpoolctl"
    except ImportError:
        threadpool_limits = _single()
