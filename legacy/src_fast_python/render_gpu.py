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

SRC = r"""
#define TAB 32
__device__ __forceinline__ int refl(int i, int n) {          // cv2.BORDER_REFLECT: fedcba|abcdefgh|hgfedcb
    if (i < 0) i = -i - 1;
    if (i >= n) i = 2 * n - i - 1;
    return i;
}
__device__ __forceinline__ void cubic_w(float x, float* c) {   // cv2 interpolateCubic, A = -0.75
    const float A = -0.75f;
    c[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    c[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    c[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    c[3] = 1.f - c[0] - c[1] - c[2];
}

extern "C" __global__ void render_acc(
    const unsigned char* __restrict__ img,    // (n, H, W, 3) uint8 BGR
    const float* __restrict__ clip,           // (n, H, W, 3) 0/1
    const float* __restrict__ ivig,           // (H, W) 1 / vignetting
    const float* __restrict__ wtab,           // (H, W) blend weight
    const float* __restrict__ R,              // (m, 9) row-major, photos in idx order
    const float* __restrict__ ginv,           // (m, 3) 1 / gain
    const float* __restrict__ gw,             // (m,)  weight factor (gain_weight)
    const int* __restrict__ pid,              // (m,)  photo index into img/clip
    const float* __restrict__ tlat,           // (H*ss, 2) cos, sin of the latitude of every sub-row
    const float* __restrict__ tlon,           // (W*ss, 2) sin, cos of the longitude of every sub-column
    int m, double f, int W, int ss,
    float* __restrict__ num, float* __restrict__ den, float* __restrict__ cov, float* __restrict__ lb)
{
    const int Wi = __W_IMG__, Hi = __H_IMG__;
    const float cx = (float)__CX__, cy = (float)__CY__, ff = (float)f;   // double precision is very slow on this GPU
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int H = W / 2;
    if (ox >= W || oy >= H) return;
    float an[3] = {0, 0, 0}, ad[3] = {0, 0, 0}, al[3] = {0, 0, 0}, ac = 0;
    for (int sy = 0; sy < ss; sy++) {
        int v = oy * ss + sy;
        float cla = tlat[2 * v], sla = tlat[2 * v + 1];
        for (int sx = 0; sx < ss; sx++) {
            int u = ox * ss + sx;
            float sl = tlon[2 * u], cl = tlon[2 * u + 1];
            float d0 = cla * sl, d1 = sla, d2 = cla * cl;
            for (int k = 0; k < m; k++) {
                const float* r = R + 9 * k;
                float c0 = d0 * r[0] + d1 * r[3] + d2 * r[6];
                float c1 = d0 * r[1] + d1 * r[4] + d2 * r[7];
                float z  = d0 * r[2] + d1 * r[5] + d2 * r[8];
                if (!(z > 0.05f)) continue;
                float x = ff * c0 / z + cx;
                float y = -ff * c1 / z + cy;
                if (!(x >= 0.f && x <= Wi - 1 && y >= 0.f && y <= Hi - 1)) continue;
                int X = __float2int_rn(x * TAB), Y = __float2int_rn(y * TAB);   // cv2 remap: 1/32 px
                int ix = X >> 5, iy = Y >> 5;
                float fx = (X & (TAB - 1)) * (1.f / TAB), fy = (Y & (TAB - 1)) * (1.f / TAB);
                int p = pid[k];
                const unsigned char* I = img + (size_t)p * Hi * Wi * 3;
                const float* C = clip + (size_t)p * Hi * Wi * 3;
                // colour: bicubic of (u8 / vig) / gain
                float wx[4], wy[4]; cubic_w(fx, wx); cubic_w(fy, wy);
                float col[3] = {0, 0, 0};
                for (int a = 0; a < 4; a++) {
                    int yy = refl(iy - 1 + a, Hi);
                    float rowc[3] = {0, 0, 0};
                    for (int b = 0; b < 4; b++) {
                        int xx = refl(ix - 1 + b, Wi);
                        float iv = ivig[yy * Wi + xx];
                        const unsigned char* q = I + ((size_t)yy * Wi + xx) * 3;
                        for (int ch = 0; ch < 3; ch++) rowc[ch] += wx[b] * ((float)q[ch] * iv * ginv[3 * k + ch]);
                    }
                    for (int ch = 0; ch < 3; ch++) col[ch] += wy[a] * rowc[ch];
                }
                // clip mask and weight: bilinear
                int x1 = refl(ix + 1, Wi), y1 = refl(iy + 1, Hi);
                float w00 = (1 - fx) * (1 - fy), w01 = fx * (1 - fy), w10 = (1 - fx) * fy, w11 = fx * fy;
                float wt = w00 * wtab[iy * Wi + ix] + w01 * wtab[iy * Wi + x1] + w10 * wtab[y1 * Wi + ix] + w11 * wtab[y1 * Wi + x1];
                float w = fmaxf(wt, 1e-4f) * gw[k];
                ac += 1.f;
                for (int ch = 0; ch < 3; ch++) {
                    float cm = w00 * C[((size_t)iy * Wi + ix) * 3 + ch] + w01 * C[((size_t)iy * Wi + x1) * 3 + ch]
                             + w10 * C[((size_t)y1 * Wi + ix) * 3 + ch] + w11 * C[((size_t)y1 * Wi + x1) * 3 + ch];
                    float wv = cm < 0.01f ? w : 0.f;
                    an[ch] += col[ch] * wv; ad[ch] += wv;
                    if (cm > 0.5f) al[ch] = fmaxf(al[ch], col[ch]);
                }
            }
        }
    }
    size_t o = (size_t)oy * W + ox;
    for (int ch = 0; ch < 3; ch++) { num[3 * o + ch] = an[ch]; den[3 * o + ch] = ad[ch]; lb[3 * o + ch] = al[ch]; }
    cov[o] = ac;
}
// ---------------------------------------------------------------- direct alignment (dense.eval_candidates)
// one block per candidate rotation: sums over the target samples -> per-channel gain -> truncated error
__device__ __forceinline__ float bil_const(const float* __restrict__ a, int w, int h, int C, int ch, int ix, int iy, float fx, float fy) {
    float s = 0.f;
    float wv[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
    int xs[4] = {ix, ix + 1, ix, ix + 1}, ys[4] = {iy, iy, iy + 1, iy + 1};
    for (int t = 0; t < 4; t++)
        if (xs[t] >= 0 && xs[t] < w && ys[t] >= 0 && ys[t] < h) s += wv[t] * a[((size_t)ys[t] * w + xs[t]) * C + ch];
    return s;
}

__device__ __forceinline__ bool sample(const float* __restrict__ rays, const float* __restrict__ m, int n,
                                       const float* __restrict__ V, const float* __restrict__ cov, int w, int h, float fv,
                                       float* ref) {
    float r0 = rays[3 * n], r1 = rays[3 * n + 1], r2 = rays[3 * n + 2];
    float v0 = r0 * m[0] + r1 * m[1] + r2 * m[2];
    float v1 = r0 * m[3] + r1 * m[4] + r2 * m[5];
    float z  = r0 * m[6] + r1 * m[7] + r2 * m[8];
    if (!(z > 0.05f)) return false;
    float x = fv * v0 / z + (w - 1) * 0.5f, y = -fv * v1 / z + (h - 1) * 0.5f;
    if (!(x >= 0.f && x <= (float)(w - 1) && y >= 0.f && y <= (float)(h - 1))) return false;
    int X = __float2int_rn(x * TAB), Y = __float2int_rn(y * TAB);        // cv2 remap: 1/32 px
    int ix = X >> 5, iy = Y >> 5;
    float fx = (X & (TAB - 1)) * (1.f / TAB), fy = (Y & (TAB - 1)) * (1.f / TAB);
    if (!(bil_const(cov, w, h, 1, 0, ix, iy, fx, fy) > 0.999f)) return false;
    for (int ch = 0; ch < 3; ch++) ref[ch] = bil_const(V, w, h, 3, ch, ix, iy, fx, fy);
    return true;
}

extern "C" __global__ void eval_cands(
    const float* __restrict__ rays, const float* __restrict__ col, const unsigned char* __restrict__ tok, int N,
    const float* __restrict__ V, const float* __restrict__ cov, int w, int h, double fvd,
    const float* __restrict__ M, float glo, float ghi, float T2,
    float* __restrict__ out)                        // (B, 8): nval, sUU[3], sUV[3], esum
{
    __shared__ float red[8][256];
    __shared__ float g[3];
    const float* m = M + 9 * blockIdx.x;
    const float fv = (float)fvd;
    int tid = threadIdx.x;
    float a[7] = {0, 0, 0, 0, 0, 0, 0};
    float ref[3];
    for (int n = tid; n < N; n += blockDim.x) {
        if (!tok[n]) continue;
        if (!sample(rays, m, n, V, cov, w, h, fv, ref)) continue;
        a[0] += 1.f;
        for (int ch = 0; ch < 3; ch++) {
            float u = col[3 * n + ch];
            a[1 + ch] += u * u; a[4 + ch] += ref[ch] * u;
        }
    }
    for (int k = 0; k < 7; k++) red[k][tid] = a[k];
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) for (int k = 0; k < 7; k++) red[k][tid] += red[k][tid + st];
        __syncthreads();
    }
    if (tid == 0) for (int ch = 0; ch < 3; ch++) g[ch] = fminf(fmaxf(red[4 + ch][0] / fmaxf(red[1 + ch][0], 1e-6f), glo), ghi);
    __syncthreads();
    float e = 0.f;
    for (int n = tid; n < N; n += blockDim.x) {
        if (!tok[n]) continue;
        if (!sample(rays, m, n, V, cov, w, h, fv, ref)) continue;
        float e2 = 0.f;
        for (int ch = 0; ch < 3; ch++) { float d = col[3 * n + ch] * g[ch] - ref[ch]; e2 += d * d; }
        e += fminf(e2 / 3.f, T2);
    }
    red[7][tid] = e;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) red[7][tid] += red[7][tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        float* o = out + 8 * blockIdx.x;
        for (int k = 0; k < 7; k++) o[k] = red[k][0];
        o[7] = red[7][0];
    }
}
"""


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
        if not self.started or self.gave_up:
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
            self.d_img = self._alloc(n * px * 3); self.d_clip = self._alloc(n * px * 3 * 4)
            self.d_vig = self._alloc(px * 4); self.d_wtab = self._alloc(px * 4)
            ker = np.ones((rd.CLIP_DILATE, rd.CLIP_DILATE), np.uint8)
            for i in range(n):
                im = np.ascontiguousarray(imgs_u8[i])
                _ck(self.cu.cuMemcpyHtoD(int(self.d_img) + i * px * 3, im.ctypes.data, px * 3))
                c = (im >= rd.CLIP_LEVEL).astype(np.uint8)
                if rd.CLIP_DILATE > 1:
                    c = cv2.dilate(c, ker)
                c = np.ascontiguousarray(c, np.float32)
                _ck(self.cu.cuMemcpyHtoD(int(self.d_clip) + i * px * 12, c.ctypes.data, c.nbytes))
            self._h2d(self.d_vig, np.float32(1.0) / rd.VIG.astype(np.float32))
            self.t["gpu_upload_s"] = time.time() - t
        except Exception as e:
            self.err = repr(e)
        finally:
            self.up.set()

    def start_upload(self, imgs_u8):
        self.upload_started = True
        threading.Thread(target=self.upload, args=(imgs_u8,), daemon=True).start()

    def usable(self):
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
        d_num = self._alloc(H * W * 12); d_den = self._alloc(H * W * 12); d_cov = self._alloc(H * W * 4); d_lb = self._alloc(H * W * 12)
        import ctypes
        vals = [ctypes.c_uint64(int(self.d_img)), ctypes.c_uint64(int(self.d_clip)), ctypes.c_uint64(int(self.d_vig)),
                ctypes.c_uint64(int(self.d_wtab))] + [ctypes.c_uint64(int(d)) for d in small] + \
               [ctypes.c_int(m), ctypes.c_double(float(f)), ctypes.c_int(W), ctypes.c_int(ss)] + \
               [ctypes.c_uint64(int(d)) for d in (d_num, d_den, d_cov, d_lb)]
        ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
        bx, by = 32, 8
        _ck(cu.cuLaunchKernel(self.fn, (W + bx - 1) // bx, (H + by - 1) // by, 1, bx, by, 1, 0, self.stream, ctypes.addressof(ptrs), 0))
        _ck(cu.cuStreamSynchronize(self.stream))
        out = {}
        for k, d, shp in (("num", d_num, (H, W, 3)), ("den", d_den, (H, W, 3)), ("cov", d_cov, (H, W)), ("lb", d_lb, (H, W, 3))):
            a = np.empty(shp, np.float32)
            _ck(cu.cuMemcpyDtoH(a.ctypes.data, d, a.nbytes)); out[k] = a
        for d in small + [d_num, d_den, d_cov, d_lb]:
            cu.cuMemFree(d)
        return out

    def render_erp(self, lins, clips, Rs, f, gains, idx=None, W=2048, ss=3, power=1.0, kind="linear",
                   interp=None, strip=32, stats=None, gain_weight=False, threads=1):
        idx = list(range(len(lins))) if idx is None else list(idx)
        t = time.time()
        with self.lock:
            a = self.accumulate(Rs, f, gains, idx, W, ss, power, kind, gain_weight)
        self.t["gpu_render_s"] = time.time() - t
        return rd.finish(a["num"], a["den"], a["lb"], a["cov"], stats, max(threads, 1))


if __name__ == "__main__":
    # Jetson 설치 때 한 번: 이 장치용 커널(cubin)을 미리 만든다.  usage: python src_fast/render_gpu.py --build
    g = GPURender()
    if "--build" in sys.argv:
        for f_ in os.listdir(g.cubin_dir) if os.path.isdir(g.cubin_dir) else []:
            if f_.startswith("pano_sm"):
                os.remove(os.path.join(g.cubin_dir, f_))
    g.start(); ok = g.ready()
    print("gpu ok" if ok else f"gpu error {g.err}", g.t, os.listdir(g.cubin_dir) if os.path.isdir(g.cubin_dir) else [])
