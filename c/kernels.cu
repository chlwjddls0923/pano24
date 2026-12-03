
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
    const unsigned char* __restrict__ clip,   // (n, H, W, 3) 0/1 (bytes: a quarter of the memory traffic of floats, same values)
    const float* __restrict__ ivig,           // (H, W) 1 / vignetting
    const float* __restrict__ wtab,           // (H, W) blend weight
    const float* __restrict__ R,              // (m, 9) row-major, photos in idx order
    const float* __restrict__ ginv,           // (m, 3) 1 / gain
    const float* __restrict__ gw,             // (m,)  weight factor (gain_weight)
    const int* __restrict__ pid,              // (m,)  photo index into img/clip
    const float* __restrict__ tlat,           // (H*ss, 2) cos, sin of the latitude of every sub-row
    const float* __restrict__ tlon,           // (W*ss, 2) sin, cos of the longitude of every sub-column
    int m, double f, int W, int ss, float zmin,
    float* __restrict__ num, float* __restrict__ den, float* __restrict__ cov, float* __restrict__ lb)
{
    const int Wi = __W_IMG__, Hi = __H_IMG__;
    const float cx = (float)__CX__, cy = (float)__CY__, ff = (float)f;   // double precision is very slow on this GPU
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int H = W / 2;
    if (ox >= W || oy >= H) return;
    float an[3] = {0, 0, 0}, ad[3] = {0, 0, 0}, al[3] = {0, 0, 0}, ac = 0;
    // photos that can reach this pixel at all: the pixel must lie inside the cone around the photo's optical axis
    // that contains the whole photo (zmin = cos of its half diagonal plus a margin wider than the pixel).  One dot
    // product per photo here instead of a full projection per photo and sub-sample below; the photos that pass go
    // through exactly the same steps in the same order as before.
    unsigned int cand = 0xffffffffu;
    if (m <= 32) {
        cand = 0;
        float a0 = tlat[2 * (oy * ss)] * tlon[2 * (ox * ss)], a1 = tlat[2 * (oy * ss) + 1], a2 = tlat[2 * (oy * ss)] * tlon[2 * (ox * ss) + 1];
        for (int k = 0; k < m; k++) {
            const float* r = R + 9 * k;
            if (a0 * r[2] + a1 * r[5] + a2 * r[8] > zmin) cand |= 1u << k;
        }
    }
    for (int sy = 0; sy < ss; sy++) {
        int v = oy * ss + sy;
        float cla = tlat[2 * v], sla = tlat[2 * v + 1];
        for (int sx = 0; sx < ss; sx++) {
            int u = ox * ss + sx;
            float sl = tlon[2 * u], cl = tlon[2 * u + 1];
            float d0 = cla * sl, d1 = sla, d2 = cla * cl;
            for (int k = 0; k < m; k++) {
                if (m <= 32 && !((cand >> k) & 1u)) continue;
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
                const unsigned char* C = clip + (size_t)p * Hi * Wi * 3;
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
                    float cm = w00 * (float)C[((size_t)iy * Wi + ix) * 3 + ch] + w01 * (float)C[((size_t)iy * Wi + x1) * 3 + ch]
                             + w10 * (float)C[((size_t)y1 * Wi + ix) * 3 + ch] + w11 * (float)C[((size_t)y1 * Wi + x1) * 3 + ch];
                    float wv = cm < 0.01f ? w : 0.f;
                    an[ch] += col[ch] * wv; ad[ch] += wv;
                    if (cm > 0.5f) al[ch] = fmaxf(al[ch], col[ch]);
                }
            }
        }
    }
    size_t o = (size_t)oy * W + ox;
    // the colour itself (render.finish: num / max(den, 1e-9) where den > 1e-5, else 0) and the 'known' flags as bytes
    // in the first bytes of den: one division pass less on the CPU and a quarter less to copy back
    unsigned char* kn = (unsigned char*)den;
    for (int ch = 0; ch < 3; ch++) {
        bool k = ad[ch] > 1e-5f;
        num[3 * o + ch] = k ? an[ch] / fmaxf(ad[ch], 1e-9f) : 0.f;
        kn[3 * o + ch] = k ? 1 : 0;
        lb[3 * o + ch] = al[ch];
    }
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
