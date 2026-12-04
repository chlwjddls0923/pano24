"""GPU 로 ERP 합성 (render.render_erp 의 가중 합 부분).  cuda-python(driver API) + 미리 컴파일한 cubin 만 쓴다.

CPU 판과 같은 계산:
  출력 화소(2048×1024)마다 ss×ss 서브픽셀 방향 → 사진마다 핀홀 투영 → 색 bicubic, 클리핑·가중치 bilinear
  (OpenCV remap 처럼 좌표를 1/32 픽셀로 맞추고 BORDER_REFLECT) → num/den/cov 블록 합, lb 블록 최대.
  사진은 원본 uint8 로 올리고 비네팅(VIG)·밝기 배율 나누기는 커널 안에서 한다.
하이라이트 채우기(뒷부분)는 CPU 코드(finish)를 그대로 쓴다.

  g = GPURender(); g.start()               # 별도 스레드: CUDA 준비 + cubin 로딩 (없으면 NVRTC 로 컴파일해 저장)
  g.start_upload(imgs_u8)                  # 사진 올리기, 별도 스레드 (SIFT 와 겹치게)
  out = g.render_erp(lins, clips, Rs, f, gains, idx=..., W=2048, ss=2, ...)   # render.render_erp 와 같은 인자
직접 정렬(dense.eval_candidates)용 커널 eval_cands 도 같은 모듈에 있다 → dense_gpu.py
"""
import os
import threading
import time

import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom import W_IMG, H_IMG, CX, CY   # noqa: E402
import render as rd

HERE = os.path.dirname(os.path.abspath(__file__))
GPU_WAIT_S = 20.0          # longest wait for GPU set-up / upload / the final render before the CPU takes over
RELEASE_AFTER_RENDER = os.environ.get("PANO_GPU_RELEASE", "1") != "0"
OUT_W = 2048              # width of the panorama the output buffers are prepared for

SRC = open(os.path.join(os.path.dirname(HERE), "c", "kernels.cu"), encoding="utf-8").read()      # CUDA kernels


def _src():
    return (SRC.replace("__W_IMG__", str(W_IMG)).replace("__H_IMG__", str(H_IMG))
            .replace("__CX__", repr(float(CX))).replace("__CY__", repr(float(CY))))


def _ck(r):
    err = r[0] if isinstance(r, tuple) else r
    if int(err) != 0:
        raise RuntimeError(f"CUDA error {err}")
    return r[1:] if isinstance(r, tuple) and len(r) > 2 else (r[1] if isinstance(r, tuple) and len(r) == 2 else None)


def build_cubin(out_path, arch):
    """NVRTC 로 cubin 을 만든다. Jetson 에서는 setup 때 한 번(엔진 빌드처럼). cuda-python 이 없으면 시스템 libnvrtc 를 직접 부른다."""
    src = _src().encode()
    opts = [f"--gpu-architecture=sm_{arch}".encode(), b"--std=c++14"]
    try:
        from cuda.bindings import nvrtc
    except ImportError:
        import cuda_ctypes
        buf = cuda_ctypes.compile_cubin(src, b"pano_gpu.cu", opts)
    else:
        prog = _ck(nvrtc.nvrtcCreateProgram(src, b"pano_gpu.cu", 0, [], []))
        r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(r[0]) != 0:
            n = _ck(nvrtc.nvrtcGetProgramLogSize(prog)); log = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.decode())
        n = _ck(nvrtc.nvrtcGetCUBINSize(prog)); buf = b" " * n
        _ck(nvrtc.nvrtcGetCUBIN(prog, buf))
    try:
        # checksum in front, written to a temporary file and renamed: the driver CRASHES the process on a damaged
        # kernel, so a half-written file must never be loaded
        import hashlib
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        tmp = f"{out_path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as fh:
            fh.write(hashlib.sha1(bytes(buf)).digest() + bytes(buf)); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, out_path)
    except OSError:
        pass                                    # read-only folder: use the kernel from memory, compile again next run
    return buf


def load_cubin(path):
    """The stored kernel, or None if it is missing or damaged (then it is compiled again)."""
    import hashlib
    try:
        with open(path, "rb") as fh:
            d = fh.read()
    except OSError:
        return None
    return d[20:] if len(d) > 20 and hashlib.sha1(d[20:]).digest() == d[:20] else None


class GPURender:
    def __init__(self, cubin_dir=None):
        self.cubin_dir = cubin_dir or os.path.join(os.path.dirname(HERE), "weights", "gpu")
        self.done = threading.Event(); self.err = None; self.t = {}
        self.up = threading.Event(); self.n = 0
        self.started = False; self.upload_started = False
        self.gave_up = False                    # set after a timeout: no further waiting, the CPU path is used
        self.closed = False                     # set by shutdown(): the GPU has been given back
        self.lock = threading.Lock()            # one GPU user at a time (direct-alignment searches run in 6 threads)

    # ---------------------------------------------------------------- setup (background)
    def start(self):
        if not self.started:
            self.started = True
            threading.Thread(target=self._init, daemon=True).start()

    def _init(self):
        try:
            t0 = time.time()
            try:
                from cuda.bindings import driver as cu
            except ImportError:                 # no cuda-python: the same driver calls through ctypes
                import cuda_ctypes as cu
            self.cu = cu
            _ck(cu.cuInit(0))
            dev = _ck(cu.cuDeviceGet(0))
            self.ctx = _ck(cu.cuDevicePrimaryCtxRetain(dev))
            self.dev = dev
            _ck(cu.cuCtxSetCurrent(self.ctx))
            mj = _ck(cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev))
            mn = _ck(cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev))
            t1 = time.time()
            import hashlib                     # the file name carries the kernel source: an old build is never reused
            path = os.path.join(self.cubin_dir, f"pano_sm{mj}{mn}_{hashlib.sha1(_src().encode()).hexdigest()[:10]}_c.cubin")
            data = load_cubin(path) or bytes(build_cubin(path, f"{mj}{mn}"))
            self.mod = _ck(cu.cuModuleLoadData(data))
            self.fn = _ck(cu.cuModuleGetFunction(self.mod, b"render_acc"))
            self.fn_eval = _ck(cu.cuModuleGetFunction(self.mod, b"eval_cands"))
            self.stream = _ck(cu.cuStreamCreate(0))
            self.t = {"gpu_ctx_s": t1 - t0, "gpu_module_s": time.time() - t1}
        except Exception as e:
            self.err = repr(e)
        finally:
            self.done.set()

    def ready(self):
        if not self.started or self.gave_up or self.closed:
            return False
        if not self.done.wait(GPU_WAIT_S):
            self.gave_up = True
            self.err = self.err or f"GPU set-up did not finish within {GPU_WAIT_S} s"
            return False
        return self.err is None

    def _alloc(self, nbytes):
        return _ck(self.cu.cuMemAlloc(max(int(nbytes), 4)))

    def _h2d(self, dptr, arr):
        arr = np.ascontiguousarray(arr)
        _ck(self.cu.cuMemcpyHtoD(dptr, arr.ctypes.data, arr.nbytes))

    def upload(self, imgs_u8):
        """사진(uint8)·클리핑 마스크·VIG 를 올린다. 사진을 읽은 직후 별도 스레드에서 부르면 SIFT 와 겹친다.
        클리핑 마스크는 render.prep_photo 와 같은 식으로 여기서 만든다."""
        import cv2
        try:
            if not self.ready():
                return
            _ck(self.cu.cuCtxSetCurrent(self.ctx))
            t = time.time()
            self.n = n = len(imgs_u8)
            px = H_IMG * W_IMG
            self.d_img = self._alloc(n * px * 3); self.d_clip = self._alloc(n * px * 3)
            self.d_vig = self._alloc(px * 4); self.d_wtab = self._alloc(px * 4)
            ker = np.ones((rd.CLIP_DILATE, rd.CLIP_DILATE), np.uint8)
            for i in range(n):
                im = np.ascontiguousarray(imgs_u8[i])
                _ck(self.cu.cuMemcpyHtoD(int(self.d_img) + i * px * 3, im.ctypes.data, px * 3))
                c = (im >= rd.CLIP_LEVEL).astype(np.uint8)
                if rd.CLIP_DILATE > 1:
                    c = cv2.dilate(c, ker)
                c = np.ascontiguousarray(c, np.uint8)
                _ck(self.cu.cuMemcpyHtoD(int(self.d_clip) + i * px * 3, c.ctypes.data, c.nbytes))
            self._h2d(self.d_vig, np.float32(1.0) / rd.VIG.astype(np.float32))
            # the output buffers of the usual panorama size, allocated here in the background instead of at render time
            self.out_key = (OUT_W, OUT_W // 2)
            self.d_out = [self._alloc(OUT_W * (OUT_W // 2) * k) for k in (12, 12, 4, 12)]
            self.t["gpu_upload_s"] = time.time() - t
        except Exception as e:
            self.err = repr(e)
        finally:
            self.up.set()

    def start_upload(self, imgs_u8):
        self.upload_started = True
        threading.Thread(target=self.upload, args=(imgs_u8,), daemon=True).start()

    def usable(self):
        if self.closed:
            self.err = self.err or "GPU already released"
            return False
        if not self.upload_started:
            self.err = self.err or "upload not started"
            return False
        if self.gave_up:
            return False
        if not self.up.wait(GPU_WAIT_S):
            self.gave_up = True
            self.err = self.err or f"photo upload did not finish within {GPU_WAIT_S} s"
            return False
        return self.err is None and self.n > 0

    def shutdown(self):
        try:
            t = time.time()
            with self.lock:
                cu = self.cu
                cu.cuCtxSetCurrent(self.ctx)
                for name in ("d_img", "d_clip", "d_vig", "d_wtab"):
                    if getattr(self, name, None) is not None:
                        cu.cuMemFree(getattr(self, name)); setattr(self, name, None)
                for d in getattr(self, "d_out", None) or []:
                    cu.cuMemFree(d)
                self.d_out = None
                cu.cuDevicePrimaryCtxRelease(self.dev)
            self.t["gpu_release_s"] = time.time() - t
        except Exception as e:                  # only a saving of time at exit
            self.t["gpu_release_error"] = repr(e)

    # ---------------------------------------------------------------- render
    def accumulate(self, Rs, f, gains, idx, W, ss, power, kind, gain_weight):
        cu = self.cu
        _ck(cu.cuCtxSetCurrent(self.ctx))
        H = W // 2
        self._h2d(self.d_wtab, rd.weight_table(kind, power, f))
        m = len(idx)
        Rm = np.stack([np.asarray(Rs[i], np.float32).ravel() for i in idx])
        ginv = np.stack([1.0 / gains[i].astype(np.float32) for i in idx]).astype(np.float32)
        gw = np.array([float(np.mean(gains[i])) ** 2 if gain_weight else 1.0 for i in idx], np.float32)
        pid = np.array(idx, np.int32)
        Wb, Hb = W * ss, H * ss
        lat = (0.5 - (np.arange(Hb) + 0.5) / Hb) * np.pi; lon = ((np.arange(Wb) + 0.5) / Wb - 0.5) * 2 * np.pi
        tlat = np.stack([np.cos(lat), np.sin(lat)], 1).astype(np.float32); tlon = np.stack([np.sin(lon), np.cos(lon)], 1).astype(np.float32)
        small = [self._alloc(a.nbytes) for a in (Rm, ginv, gw, pid, tlat, tlon)]
        for d, a in zip(small, (Rm, ginv, gw, pid, tlat, tlon)):
            self._h2d(d, a)
        ready_made = getattr(self, "out_key", None) == (W, H) and getattr(self, "d_out", None)
        if ready_made:
            d_num, d_den, d_cov, d_lb = self.d_out
        else:
            d_num = self._alloc(H * W * 12); d_den = self._alloc(H * W * 12); d_cov = self._alloc(H * W * 4); d_lb = self._alloc(H * W * 12)
        # cos(half diagonal of a photo + 1 degree): outside this cone around its axis a photo cannot cover a pixel
        zmin = float(np.cos(np.arctan(np.hypot(W_IMG - 1, H_IMG - 1) / 2.0 / float(f)) + np.radians(1.0)))
        import ctypes
        vals = [ctypes.c_uint64(int(self.d_img)), ctypes.c_uint64(int(self.d_clip)), ctypes.c_uint64(int(self.d_vig)),
                ctypes.c_uint64(int(self.d_wtab))] + [ctypes.c_uint64(int(d)) for d in small] + \
               [ctypes.c_int(m), ctypes.c_double(float(f)), ctypes.c_int(W), ctypes.c_int(ss), ctypes.c_float(zmin)] + \
               [ctypes.c_uint64(int(d)) for d in (d_num, d_den, d_cov, d_lb)]
        ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
        bx, by = 32, 8
        _ck(cu.cuLaunchKernel(self.fn, (W + bx - 1) // bx, (H + by - 1) // by, 1, bx, by, 1, 0, self.stream, ctypes.addressof(ptrs), 0))
        _ck(cu.cuStreamSynchronize(self.stream))
        out = {}
        for k, d, shp, dt in (("out", d_num, (H, W, 3), np.float32), ("known", d_den, (H, W, 3), np.uint8), ("cov", d_cov, (H, W), np.float32),
                              ("lb", d_lb, (H, W, 3), np.float32)):
            a = np.empty(shp, dt)
            _ck(cu.cuMemcpyDtoH(a.ctypes.data, d, a.nbytes)); out[k] = a
        for d in small + ([] if ready_made else [d_num, d_den, d_cov, d_lb]):
            cu.cuMemFree(d)
        return out

    def render_erp(self, lins, clips, Rs, f, gains, idx=None, W=2048, ss=3, power=1.0, kind="linear",
                   interp=None, strip=32, stats=None, gain_weight=False, threads=1):
        idx = list(range(len(lins))) if idx is None else list(idx)
        t = time.time()
        with self.lock:
            a = self.accumulate(Rs, f, gains, idx, W, ss, power, kind, gain_weight)
        self.t["gpu_render_s"] = time.time() - t
        if RELEASE_AFTER_RENDER:
            # the GPU is not needed any more: give its memory and the context back now, on a spare core, while the
            # CPU finishes the image.  At exit the same work is done by the system and the process waits for it.
            self.closed = True
            threading.Thread(target=self.shutdown, daemon=True).start()
        return rd.finish(None, None, a["lb"], a["cov"], stats, max(threads, 1), pre=(a["out"], a["known"].view(np.bool_)))


if __name__ == "__main__":
    # Jetson 설치 때 한 번: 이 장치용 커널(cubin)을 미리 만든다.  usage: python python/render_gpu.py --build
    g = GPURender()
    if "--build" in sys.argv:
        for f_ in os.listdir(g.cubin_dir) if os.path.isdir(g.cubin_dir) else []:
            if f_.startswith("pano_sm"):
                os.remove(os.path.join(g.cubin_dir, f_))
    g.start(); ok = g.ready()
    print("gpu ok" if ok else f"gpu error {g.err}", g.t, os.listdir(g.cubin_dir) if os.path.isdir(g.cubin_dir) else [])
