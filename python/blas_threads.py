"""BLAS thread limits, with or without the threadpoolctl package.

With threadpoolctl the BLAS libraries are limited to one thread only inside our own thread pools.
Without it they are limited to one thread for the whole run (the heavy BLAS work is all inside the pools).
That has to be decided before numpy is imported, so the entry points import this module first."""
import contextlib
import os
import sys

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    if "numpy" not in sys.modules:
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    @contextlib.contextmanager
    def threadpool_limits(limits=None, user_api=None):
        yield
