"""직접 정렬의 후보 평가(dense.eval_candidates)를 GPU 로 (render_gpu 의 eval_cands 커널).

CPU 판과 같은 계산: 후보 회전마다 대상 사진 샘플을 기준 화면에 투영 → bilinear(1/32 픽셀, 바깥 0) →
유효 샘플로 채널별 밝기 배율(sUV/sUU, 제한) → 잘린 평균 제곱 오차.  후보 하나 = GPU 블록 하나.
대상 사진 샘플(Target)과 기준 화면(V, cov)은 한 번 올려 두고 다시 쓴다.

  install(gpu)   # dense.eval_candidates 를 바꾼다. coarse_search·refine 은 그대로 이것을 부른다.
"""
import collections
import ctypes
import time
import weakref

import numpy as np

import dense as dn
from render_gpu import _ck

_CPU = dn.eval_candidates
STATS = {"calls": 0, "cands": 0, "gpu_s": 0.0, "fallback": 0, "error": None}


class DenseGPU:
    @property
    def cu(self):
        return self.g.cu

    def __init__(self, g):
        self.g = g
        self.failed = None
        self.views = collections.OrderedDict()     # id(V) -> (V, cov, d_V, d_cov)
        self.scratch = {}                           # name -> (ptr, nbytes)

    def _buf(self, name, nbytes):
        p = self.scratch.get(name)
        if p is None or p[1] < nbytes:
            if p is not None:
                self.cu.cuMemFree(p[0])
            p = (self.g._alloc(nbytes * 2), nbytes * 2)
            self.scratch[name] = p
        return p[0]

    def _target(self, tgt):
        d = getattr(tgt, "_gpu", None)
        if d is None:
            rays = np.ascontiguousarray(tgt.rays, np.float32); col = np.ascontiguousarray(tgt.col, np.float32)
            ok = np.ascontiguousarray(tgt.ok, np.uint8)
            d = tuple(self.g._alloc(a.nbytes) for a in (rays, col, ok))
            for p, a in zip(d, (rays, col, ok)):
                self.g._h2d(p, a)
            tgt._gpu = d
            cu, ctx, g = self.g.cu, self.g.ctx, self.g
            def free(ptrs=d):
                try:
                    if g.closed:                # the context was given back after the render: nothing left to free
                        return
                    cu.cuCtxSetCurrent(ctx)
                    for q in ptrs:
                        cu.cuMemFree(q)
                except Exception:
                    pass
            weakref.finalize(tgt, free)
        return d

    def _view(self, V, cov):
        e = self.views.get(id(V))
        if e is None or e[0] is not V:
            Va = np.ascontiguousarray(V, np.float32); ca = np.ascontiguousarray(cov, np.float32)
            dV, dc = self.g._alloc(Va.nbytes), self.g._alloc(ca.nbytes)
            self.g._h2d(dV, Va); self.g._h2d(dc, ca)
            e = (V, cov, dV, dc)
            self.views[id(V)] = e
            while len(self.views) > 48:             # oldest views are not used again
                _, old = self.views.popitem(last=False)
                self.cu.cuMemFree(old[2]); self.cu.cuMemFree(old[3])
        else:
            self.views.move_to_end(id(V))
        return e[2], e[3]

    def eval(self, tgt, R_batch, V, cov, Rv, fv, T, gain_lim):
        h, w = V.shape[:2]
        Rb = np.asarray(R_batch)
        M = np.ascontiguousarray(np.einsum("ji,bjk->bik", Rv, Rb).astype(np.float32))      # Rv^T R
        B = len(M)
        with self.g.lock:
            _ck(self.cu.cuCtxSetCurrent(self.g.ctx))
            d_rays, d_col, d_ok = self._target(tgt)
            d_V, d_cov = self._view(V, cov)
            d_M = self._buf("M", M.nbytes); self.g._h2d(d_M, M)
            d_out = self._buf("out", B * 32)
            vals = [ctypes.c_uint64(int(d_rays)), ctypes.c_uint64(int(d_col)), ctypes.c_uint64(int(d_ok)), ctypes.c_int(tgt.N),
                    ctypes.c_uint64(int(d_V)), ctypes.c_uint64(int(d_cov)), ctypes.c_int(w), ctypes.c_int(h), ctypes.c_double(float(fv)),
                    ctypes.c_uint64(int(d_M)), ctypes.c_float(gain_lim[0]), ctypes.c_float(gain_lim[1]), ctypes.c_float(T * T),
                    ctypes.c_uint64(int(d_out))]
            ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
            _ck(self.cu.cuLaunchKernel(self.g.fn_eval, B, 1, 1, 256, 1, 1, 0, self.g.stream, ctypes.addressof(ptrs), 0))
            out = np.empty((B, 8), np.float32)
            _ck(self.cu.cuMemcpyDtoHAsync(out.ctypes.data, d_out, out.nbytes, self.g.stream))
            _ck(self.cu.cuStreamSynchronize(self.g.stream))
        return out


GPU_DENSE = None


def eval_candidates_gpu(tgt, R_batch, V, cov, Rv, fv, T=20.0, min_overlap=0.10, gain_lim=(0.72, 1.38), chunk=128, return_gain=False):
    """dense.eval_candidates 와 같은 인자·반환."""
    if GPU_DENSE is None or GPU_DENSE.failed or not GPU_DENSE.g.ready():
        STATS["fallback"] += 1
        return _CPU(tgt, R_batch, V, cov, Rv, fv, T, min_overlap, gain_lim, chunk, return_gain)
    t = time.time()
    try:
        o = GPU_DENSE.eval(tgt, R_batch, V, cov, Rv, fv, T, gain_lim).astype(np.float64)
    except Exception as e:                      # keep going on the CPU; never lose the panorama to a GPU error
        GPU_DENSE.failed = repr(e); STATS["fallback"] += 1; STATS["error"] = repr(e)
        return _CPU(tgt, R_batch, V, cov, Rv, fv, T, min_overlap, gain_lim, chunk, return_gain)
    nval = o[:, 0]
    g = np.clip(o[:, 4:7] / np.maximum(o[:, 1:4], 1e-6), gain_lim[0], gain_lim[1])
    nok = float(tgt.ok.sum())
    cst = o[:, 7] / np.maximum(nval, 1)
    costs = np.where(nval >= min_overlap * nok, cst, 1e9)
    overlap = nval / max(nok, 1)
    STATS["calls"] += 1; STATS["cands"] += len(o); STATS["gpu_s"] += time.time() - t
    if return_gain:
        return costs, overlap, g
    return costs, overlap


def install(g):
    global GPU_DENSE
    GPU_DENSE = DenseGPU(g)
    dn.eval_candidates = eval_candidates_gpu
