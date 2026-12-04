/* C versions of the single-core numpy stages (same arithmetic).  Built by native.py; without the library the
 * Python code is used.  All matrices are row-major doubles unless noted. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- descriptor matching
 * S (n x m, float32 similarities): best, second best and index for every row and every column. */
#define L 8
void best2(const float *restrict S, int n, int m, int *restrict ri, float *restrict rb, float *restrict rs,
           int *restrict ci, float *restrict cb, float *restrict cs)
{
    for (int j = 0; j < m; j++) { cb[j] = -2.f; cs[j] = -2.f; ci[j] = 0; }
    for (int i = 0; i < n; i++) {
        const float *restrict s = S + (size_t)i * m;
        for (int j = 0; j < m; j++) {
            float v = s[j], b = cb[j], c = cs[j];
            int gt = v > b;
            float lo = gt ? b : v;
            cs[j] = lo > c ? lo : c;
            cb[j] = gt ? v : b;
            ci[j] = gt ? i : ci[j];
        }
        float b[L], c[L]; int x[L];
        for (int l = 0; l < L; l++) { b[l] = -2.f; c[l] = -2.f; x[l] = 0; }
        int j = 0;
        for (; j + L <= m; j += L)
            for (int l = 0; l < L; l++) {
                float v = s[j + l], bb = b[l], cc = c[l];
                int gt = v > bb;
                float lo = gt ? bb : v;
                c[l] = lo > cc ? lo : cc;
                b[l] = gt ? v : bb;
                x[l] = gt ? j + l : x[l];
            }
        float B = -2.f, C = -2.f; int X = 0;
        for (int l = 0; l < L; l++) {
            if (b[l] > B || (b[l] == B && x[l] < X)) { if (B > C) C = B; B = b[l]; X = x[l]; } else if (b[l] > C) C = b[l];
            if (c[l] > C) C = c[l];
        }
        for (; j < m; j++) { if (s[j] > B) { C = B; B = s[j]; X = j; } else if (s[j] > C) C = s[j]; }
        ri[i] = X; rb[i] = B; rs[i] = C;
    }
}

/* ---------------------------------------------------------------- rotation helpers */
/* rotation R maximising sum b.(R a) for M = sum b a^T: largest eigenvector of Horn's 4x4 matrix (Jacobi) */
static void horn(const double *M, double *R)
{
    double xx = M[0], yx = M[1], zx = M[2], xy = M[3], yy = M[4], zy = M[5], xz = M[6], yz = M[7], zz = M[8];
    /* M[i][j] = sum b_i a_j ; Sxy (a_x b_y) = M[1][0] = xy */
    double A[4][4] = {{xx + yy + zz, yz - zy, zx - xz, xy - yx},
                      {yz - zy, xx - yy - zz, xy + yx, zx + xz},
                      {zx - xz, xy + yx, -xx + yy - zz, yz + zy},
                      {xy - yx, zx + xz, yz + zy, -xx - yy + zz}};
    double V[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    for (int sweep = 0; sweep < 30; sweep++) {
        double off = 0, dg = 0;
        for (int p = 0; p < 4; p++) { dg += A[p][p] * A[p][p]; for (int q = p + 1; q < 4; q++) off += A[p][q] * A[p][q]; }
        if (off <= 1e-32 * dg) break;
        for (int p = 0; p < 3; p++)
            for (int q = p + 1; q < 4; q++) {
                if (A[p][q] == 0) continue;
                double th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
                double t = (th >= 0 ? 1 : -1) / (fabs(th) + sqrt(th * th + 1)), c = 1 / sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < 4; k++) { double u = A[k][p], v = A[k][q]; A[k][p] = c * u - s * v; A[k][q] = s * u + c * v; }
                for (int k = 0; k < 4; k++) { double u = A[p][k], v = A[q][k]; A[p][k] = c * u - s * v; A[q][k] = s * u + c * v; }
                for (int k = 0; k < 4; k++) { double u = V[k][p], v = V[k][q]; V[k][p] = c * u - s * v; V[k][q] = s * u + c * v; }
            }
    }
    int m = 0;
    for (int k = 1; k < 4; k++) if (A[k][k] > A[m][m]) m = k;
    double w = V[0][m], x = V[1][m], y = V[2][m], z = V[3][m];
    R[0] = w * w + x * x - y * y - z * z; R[1] = 2 * (x * y - w * z); R[2] = 2 * (x * z + w * y);
    R[3] = 2 * (x * y + w * z); R[4] = w * w - x * x + y * y - z * z; R[5] = 2 * (y * z - w * x);
    R[6] = 2 * (x * z - w * y); R[7] = 2 * (y * z + w * x); R[8] = w * w - x * x - y * y + z * z;
}

static inline void cross(const double *u, const double *v, double *o)
{
    o[0] = u[1] * v[2] - u[2] * v[1]; o[1] = u[2] * v[0] - u[0] * v[2]; o[2] = u[0] * v[1] - u[1] * v[0];
}

static inline void bear(double X, double Y, double f, double cx, double cy, double *d)
{
    double a = (X - cx) / f, b = -(Y - cy) / f, s = 1 / sqrt(a * a + b * b + 1);
    d[0] = a * s; d[1] = b * s; d[2] = s;
}

static int inliers(const double *restrict A, const double *restrict B, int n, const double *restrict R, double ct)
{
    const double *a0 = A, *a1 = A + n, *a2 = A + 2 * n, *b0 = B, *b1 = B + n, *b2 = B + 2 * n;
    long c = 0;
    for (int i = 0; i < n; i++) {
        double d = b0[i] * (R[0] * a0[i] + R[1] * a1[i] + R[2] * a2[i]) + b1[i] * (R[3] * a0[i] + R[4] * a1[i] + R[5] * a2[i])
                 + b2[i] * (R[6] * a0[i] + R[7] * a1[i] + R[8] * a2[i]);
        c += d > ct;
    }
    return (int)c;
}

/* register.ransac_rotation for one pair.  Returns 1 if a hypothesis was found. */
int ransac(const double *x1, const double *x2, int n, double f, double cx, double cy, double thr,
           const long long *I1, const long long *I2, int iters, double *R, unsigned char *inl)
{
    double *A = malloc(sizeof(double) * 6 * n), *B = A + 3 * n;
    for (int i = 0; i < n; i++) {
        double d[3];
        bear(x1[2 * i], x1[2 * i + 1], f, cx, cy, d); A[i] = d[0]; A[n + i] = d[1]; A[2 * n + i] = d[2];
        bear(x2[2 * i], x2[2 * i + 1], f, cx, cy, d); B[i] = d[0]; B[n + i] = d[1]; B[2 * n + i] = d[2];
    }
    double ct = cos(thr), c3 = cos(3.0 * 3.14159265358979323846 / 180);
    int best = -1;
    for (int k = 0; k < iters; k++) {
        int p = (int)I1[k], q = (int)I2[k];
        if (p == q) continue;
        double a1[3] = {A[p], A[n + p], A[2 * n + p]}, a2[3] = {A[q], A[n + q], A[2 * n + q]};
        double b1[3] = {B[p], B[n + p], B[2 * n + p]}, b2[3] = {B[q], B[n + q], B[2 * n + q]};
        double ca = a1[0] * a2[0] + a1[1] * a2[1] + a1[2] * a2[2], cb = b1[0] * b2[0] + b1[1] * b2[1] + b1[2] * b2[2];
        if (!(ca < c3)) continue;
        if (!(fabs(acos(fmax(fmin(ca, 1), -1)) - acos(fmax(fmin(cb, 1), -1))) < 2 * thr)) continue;
        double e2[3], e3[3], g2[3], g3[3], s, H[9];
        cross(a1, a2, e2); s = sqrt(e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]) + 1e-12; for (int t = 0; t < 3; t++) e2[t] /= s;
        cross(a1, e2, e3);
        cross(b1, b2, g2); s = sqrt(g2[0] * g2[0] + g2[1] * g2[1] + g2[2] * g2[2]) + 1e-12; for (int t = 0; t < 3; t++) g2[t] /= s;
        cross(b1, g2, g3);
        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) H[3 * r + c] = b1[r] * a1[c] + g2[r] * e2[c] + g3[r] * e3[c];
        int c = inliers(A, B, n, H, ct);
        if (c > best) { best = c; memcpy(R, H, sizeof H); }
    }
    memset(inl, 0, n);
    if (best >= 0)
        for (int rep = 0; rep < 4; rep++) {
            int c = 0; double M[9] = {0};
            for (int i = 0; i < n; i++) {
                double a[3] = {A[i], A[n + i], A[2 * n + i]}, b[3] = {B[i], B[n + i], B[2 * n + i]}, d = 0;
                for (int r = 0; r < 3; r++) d += b[r] * (R[3 * r] * a[0] + R[3 * r + 1] * a[1] + R[3 * r + 2] * a[2]);
                inl[i] = d > ct;
                if (inl[i]) { c++; for (int r = 0; r < 3; r++) for (int t = 0; t < 3; t++) M[3 * r + t] += b[r] * a[t]; }
            }
            if (c < 3 || rep == 3) break;
            horn(M, R);
        }
    free(A);
    return best >= 0;
}

/* ---------------------------------------------------------------- bundle adjustment
 * robust cost of all matches; with H != NULL also the normal equations (npar = 3n + 1, accumulated into zeros) */
double ba(const double *P, const double *Q, const double *Wt, const int *seg, const int *Is, const int *Js, int npairs,
          const double *Rs, int n, double f, double cx, double cy, double hub, double *H, double *g, double *err)
{
    int N = 3 * n + 1; double cost = 0;
    for (int p = 0; p < npairs; p++) {
        int I = Is[p], J = Js[p]; const double *Ri = Rs + 9 * I, *Rj = Rs + 9 * J;
        double Hii[9] = {0}, Hjj[9] = {0}, Hij[9] = {0}, gi[3] = {0}, gj[3] = {0}, hi[3] = {0}, hj[3] = {0}, hff = 0, gf = 0;
        for (int k = seg[p]; k < seg[p + 1]; k++) {
            double a[3], b[3], wa[3], wb[3], r[3];
            bear(P[2 * k], P[2 * k + 1], f, cx, cy, a); bear(Q[2 * k], Q[2 * k + 1], f, cx, cy, b);
            for (int t = 0; t < 3; t++) {
                wa[t] = Ri[3 * t] * a[0] + Ri[3 * t + 1] * a[1] + Ri[3 * t + 2] * a[2];
                wb[t] = Rj[3 * t] * b[0] + Rj[3 * t + 1] * b[1] + Rj[3 * t + 2] * b[2];
                r[t] = wa[t] - wb[t];
            }
            double e = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) * f;
            cost += Wt[k] * (e < hub ? 0.5 * e * e : hub * (e - 0.5 * hub));
            if (err) err[k] = e;
            if (!H) continue;
            double s = Wt[k] * (e < hub ? 1.0 : hub / e) * f * f, da[3], db[3], df[3], u[3];
            /* derivative of the rays with respect to log f: (dn - a (a.dn)) / |n|, dn = (-nx, -ny, 0), n = a / a_z */
            double q = a[0] * a[0] + a[1] * a[1]; da[0] = -a[0] + a[0] * q; da[1] = -a[1] + a[1] * q; da[2] = a[2] * q;
            q = b[0] * b[0] + b[1] * b[1]; db[0] = -b[0] + b[0] * q; db[1] = -b[1] + b[1] * q; db[2] = b[2] * q;
            for (int t = 0; t < 3; t++)
                df[t] = Ri[3 * t] * da[0] + Ri[3 * t + 1] * da[1] + Ri[3 * t + 2] * da[2] - Rj[3 * t] * db[0] - Rj[3 * t + 1] * db[1] - Rj[3 * t + 2] * db[2];
            double na = wa[0] * wa[0] + wa[1] * wa[1] + wa[2] * wa[2], nb = wb[0] * wb[0] + wb[1] * wb[1] + wb[2] * wb[2];
            double ab = wa[0] * wb[0] + wa[1] * wb[1] + wa[2] * wb[2];
            for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) {
                double id = x == y;
                Hii[3 * x + y] += s * (na * id - wa[x] * wa[y]); Hjj[3 * x + y] += s * (nb * id - wb[x] * wb[y]);
                Hij[3 * x + y] += s * (wb[x] * wa[y] - ab * id);
            }
            cross(wa, r, u); for (int t = 0; t < 3; t++) gi[t] += s * u[t];
            cross(wb, r, u); for (int t = 0; t < 3; t++) gj[t] -= s * u[t];
            cross(wa, df, u); for (int t = 0; t < 3; t++) hi[t] += s * u[t];
            cross(wb, df, u); for (int t = 0; t < 3; t++) hj[t] -= s * u[t];
            hff += s * (df[0] * df[0] + df[1] * df[1] + df[2] * df[2]); gf += s * (df[0] * r[0] + df[1] * r[1] + df[2] * r[2]);
        }
        if (!H) continue;
        for (int x = 0; x < 3; x++) {
            for (int y = 0; y < 3; y++) {
                H[(3 * I + x) * N + 3 * I + y] += Hii[3 * x + y]; H[(3 * J + x) * N + 3 * J + y] += Hjj[3 * x + y];
                H[(3 * I + x) * N + 3 * J + y] += Hij[3 * x + y]; H[(3 * J + y) * N + 3 * I + x] += Hij[3 * x + y];
            }
            g[3 * I + x] += gi[x]; g[3 * J + x] += gj[x];
            H[(3 * I + x) * N + N - 1] += hi[x]; H[(N - 1) * N + 3 * I + x] += hi[x];
            H[(3 * J + x) * N + N - 1] += hj[x]; H[(N - 1) * N + 3 * J + x] += hj[x];
        }
        H[N * N - 1] += hff; g[N - 1] += gf;
    }
    return cost;
}

/* ---------------------------------------------------------------- guided matching
 * photo j's features in a grid of cells of size `rad`: start (nx*ny+1), item (nj) */
static inline int cell(double v, double rad, int n) { int c = (int)floor(v / rad); return c < 0 ? 0 : c >= n ? n - 1 : c; }

void grid(const double *xy, int n, double rad, int nx, int ny, int *start, int *item)
{
    memset(start, 0, sizeof(int) * (nx * ny + 1));
    for (int i = 0; i < n; i++) start[cell(xy[2 * i + 1], rad, ny) * nx + cell(xy[2 * i], rad, nx) + 1]++;
    for (int c = 0; c < nx * ny; c++) start[c + 1] += start[c];
    int *pos = malloc(sizeof(int) * nx * ny); memcpy(pos, start, sizeof(int) * nx * ny);
    for (int i = 0; i < n; i++) item[pos[cell(xy[2 * i + 1], rad, ny) * nx + cell(xy[2 * i], rad, nx)]++] = i;
    free(pos);
}

/* M = Rj^T Ri.  Among the 4 nearest features within rad of the projected position take the most similar one
 * (> min_sim); one partner per feature of j.  Returns the number of matches (oi, oj ordered by oj). */
int guided(const double *xi, const float *di, int ni, const double *xj, const float *dj, int nj, const int *start, const int *item,
           int nx, int ny, const double *M, double f, double cx, double cy, double W, double Ht, double rad, double min_sim, int *oi, int *oj)
{
    float *bs = malloc(sizeof(float) * nj); int *bi = malloc(sizeof(int) * nj);
    for (int j = 0; j < nj; j++) { bs[j] = (float)min_sim; bi[j] = -1; }
    for (int i = 0; i < ni; i++) {
        double a[3]; bear(xi[2 * i], xi[2 * i + 1], f, cx, cy, a);
        double z = M[6] * a[0] + M[7] * a[1] + M[8] * a[2];
        if (!(z > 0.2)) continue;
        double px = f * (M[0] * a[0] + M[1] * a[1] + M[2] * a[2]) / z + cx, py = -f * (M[3] * a[0] + M[4] * a[1] + M[5] * a[2]) / z + cy;
        if (!(px > -rad && px < W + rad && py > -rad && py < Ht + rad)) continue;
        int gx = (int)floor(px / rad), gy = (int)floor(py / rad), nn = 0, id[4]; double dd[4];
        for (int y = gy - 1; y <= gy + 1; y++) for (int x = gx - 1; x <= gx + 1; x++) {
            if (x < 0 || y < 0 || x >= nx || y >= ny) continue;
            for (int k = start[y * nx + x]; k < start[y * nx + x + 1]; k++) {
                int j = item[k]; double u = xj[2 * j] - px, v = xj[2 * j + 1] - py, d = u * u + v * v;
                if (!(d < rad * rad) || (nn == 4 && d >= dd[3])) continue;
                int t = nn < 4 ? nn++ : 3;
                while (t > 0 && dd[t - 1] > d) { dd[t] = dd[t - 1]; id[t] = id[t - 1]; t--; }
                dd[t] = d; id[t] = j;
            }
        }
        float best = -1.f; int bj = -1;
        for (int t = 0; t < nn; t++) {
            const float *p = di + 128 * (size_t)i, *q = dj + 128 * (size_t)id[t]; float s[8] = {0};
            for (int k = 0; k < 128; k += 8) for (int l = 0; l < 8; l++) s[l] += p[k + l] * q[k + l];
            float v = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
            if (v > best) { best = v; bj = id[t]; }
        }
        if (bj >= 0 && best > bs[bj]) { bs[bj] = best; bi[bj] = i; }
    }
    int m = 0;
    for (int j = 0; j < nj; j++) if (bi[j] >= 0) { oi[m] = bi[j]; oj[m++] = j; }
    free(bs); free(bi);
    return m;
}

/* ---------------------------------------------------------------- descriptor matching, all pairs in one call
 * Descriptors are uint8 (RootSIFT x 512), so the similarity of two descriptors is an integer dot product:
 * one instruction per 16 values, and a photo's descriptor table (128 bytes a row) stays in the cache.  No
 * n x m matrix is stored and the pairs run on threads of this library (no interpreter lock in the way).
 * The selection is the one of match_desc: mutual nearest neighbours that pass the ratio test in at least
 * one direction; equal similarities resolve to the lower index. */
#include <pthread.h>
#include <stdint.h>
#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif
#define DLEN 128

static void row_dots(const uint8_t *restrict a, const uint8_t *restrict B, int m, int32_t *restrict v)
{
#if defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t a0 = vld1q_u8(a), a1 = vld1q_u8(a + 16), a2 = vld1q_u8(a + 32), a3 = vld1q_u8(a + 48),
                     a4 = vld1q_u8(a + 64), a5 = vld1q_u8(a + 80), a6 = vld1q_u8(a + 96), a7 = vld1q_u8(a + 112);
    const uint32x4_t z = vdupq_n_u32(0);
    for (int j = 0; j < m; j++) {
        const uint8_t *b = B + (size_t)j * DLEN;
        uint32x4_t s0 = vdotq_u32(z, a0, vld1q_u8(b)), s1 = vdotq_u32(z, a1, vld1q_u8(b + 16));
        uint32x4_t s2 = vdotq_u32(z, a2, vld1q_u8(b + 32)), s3 = vdotq_u32(z, a3, vld1q_u8(b + 48));
        s0 = vdotq_u32(s0, a4, vld1q_u8(b + 64)); s1 = vdotq_u32(s1, a5, vld1q_u8(b + 80));
        s2 = vdotq_u32(s2, a6, vld1q_u8(b + 96)); s3 = vdotq_u32(s3, a7, vld1q_u8(b + 112));
        v[j] = (int32_t)vaddvq_u32(vaddq_u32(vaddq_u32(s0, s1), vaddq_u32(s2, s3)));
    }
#else
    for (int j = 0; j < m; j++) {
        const uint8_t *b = B + (size_t)j * DLEN;
        uint32_t s = 0;
        for (int k = 0; k < DLEN; k++) s += (uint32_t)a[k] * b[k];
        v[j] = (int32_t)s;
    }
#endif
}

#if defined(__ARM_FEATURE_DOTPROD)
/* one row of the first photo against all m descriptors of the second: column statistics (cb, cs, ci) and the row's
 * best / second best / index, four descriptors per step, everything in vector registers */
static void row_step(const uint8_t *restrict a, const uint8_t *restrict B, int m, int i, int32_t *restrict cb, int32_t *restrict cs,
                     int32_t *restrict ci, int32_t *rbest, int32_t *rsecond, int32_t *rindex)
{
    const uint8x16_t a0 = vld1q_u8(a), a1 = vld1q_u8(a + 16), a2 = vld1q_u8(a + 32), a3 = vld1q_u8(a + 48),
                     a4 = vld1q_u8(a + 64), a5 = vld1q_u8(a + 80), a6 = vld1q_u8(a + 96), a7 = vld1q_u8(a + 112);
    const uint32x4_t z = vdupq_n_u32(0);
    const int32_t first[4] = {0, 1, 2, 3};
    int32x4_t lb = vdupq_n_s32(-1), lc = vdupq_n_s32(-1), lx = vdupq_n_s32(0), jv = vld1q_s32(first);
    const int32x4_t vi = vdupq_n_s32(i), four = vdupq_n_s32(4);
    int j = 0;
#define DOT1(b) vaddq_u32(vdotq_u32(vdotq_u32(vdotq_u32(vdotq_u32(z, a0, vld1q_u8(b)), a2, vld1q_u8((b) + 32)), a4, vld1q_u8((b) + 64)), a6, vld1q_u8((b) + 96)), \
                          vdotq_u32(vdotq_u32(vdotq_u32(vdotq_u32(z, a1, vld1q_u8((b) + 16)), a3, vld1q_u8((b) + 48)), a5, vld1q_u8((b) + 80)), a7, vld1q_u8((b) + 112)))
    for (; j + 4 <= m; j += 4) {
        const uint8_t *b = B + (size_t)j * DLEN;
        uint32x4_t s0 = DOT1(b), s1 = DOT1(b + DLEN), s2 = DOT1(b + 2 * DLEN), s3 = DOT1(b + 3 * DLEN);
        int32x4_t v = vreinterpretq_s32_u32(vpaddq_u32(vpaddq_u32(s0, s1), vpaddq_u32(s2, s3)));
        int32x4_t b4 = vld1q_s32(cb + j), c4 = vld1q_s32(cs + j), i4 = vld1q_s32(ci + j);
        vst1q_s32(cs + j, vmaxq_s32(c4, vminq_s32(v, b4)));
        vst1q_s32(ci + j, vbslq_s32(vcgtq_s32(v, b4), vi, i4));
        vst1q_s32(cb + j, vmaxq_s32(v, b4));
        lc = vmaxq_s32(lc, vminq_s32(v, lb));
        lx = vbslq_s32(vcgtq_s32(v, lb), jv, lx);
        lb = vmaxq_s32(v, lb);
        jv = vaddq_s32(jv, four);
    }
    int32_t b[4], c[4], x[4]; vst1q_s32(b, lb); vst1q_s32(c, lc); vst1q_s32(x, lx);
    int32_t best = -1, second = -1; int at = 0;
    for (int l = 0; l < 4; l++) {
        if (b[l] > best || (b[l] == best && x[l] < at)) { if (best > second) second = best; best = b[l]; at = x[l]; } else if (b[l] > second) second = b[l];
        if (c[l] > second) second = c[l];
    }
    for (; j < m; j++) {
        int32_t v = (int32_t)vaddvq_u32(DOT1(B + (size_t)j * DLEN)), bb = cb[j];
        if (v > bb) { cs[j] = bb; cb[j] = v; ci[j] = i; } else if (v > cs[j]) cs[j] = v;
        if (v > best) { second = best; best = v; at = j; } else if (v > second) second = v;
    }
#undef DOT1
    *rbest = best; *rsecond = second; *rindex = at;
}

/* the same for two rows at once: every descriptor of the second photo is loaded once and used for both rows
 * (the loads, not the multiplications, limit the single-row loop).  Row i is applied to the column statistics
 * before row i + 1, as if they had been processed one after the other. */
static void row_step2(const uint8_t *restrict a, const uint8_t *restrict B, int m, int i, int32_t *restrict cb, int32_t *restrict cs,
                      int32_t *restrict ci, int32_t *rbest, int32_t *rsecond, int32_t *rindex)
{
    const uint8_t *c = a + DLEN;
    const uint8x16_t a0 = vld1q_u8(a), a1 = vld1q_u8(a + 16), a2 = vld1q_u8(a + 32), a3 = vld1q_u8(a + 48),
                     a4 = vld1q_u8(a + 64), a5 = vld1q_u8(a + 80), a6 = vld1q_u8(a + 96), a7 = vld1q_u8(a + 112);
    const uint8x16_t c0 = vld1q_u8(c), c1 = vld1q_u8(c + 16), c2 = vld1q_u8(c + 32), c3 = vld1q_u8(c + 48),
                     c4 = vld1q_u8(c + 64), c5 = vld1q_u8(c + 80), c6 = vld1q_u8(c + 96), c7 = vld1q_u8(c + 112);
    const uint32x4_t z = vdupq_n_u32(0);
    const int32_t first[4] = {0, 1, 2, 3};
    int32x4_t lb = vdupq_n_s32(-1), lc = vdupq_n_s32(-1), lx = vdupq_n_s32(0), jv = vld1q_s32(first);
    int32x4_t mb = vdupq_n_s32(-1), mc = vdupq_n_s32(-1), mx = vdupq_n_s32(0);
    const int32x4_t vi = vdupq_n_s32(i), vk = vdupq_n_s32(i + 1), four = vdupq_n_s32(4);
    int j = 0;
#define DOT2(b, S, T) do { \
        const uint8x16_t b0 = vld1q_u8(b), b1 = vld1q_u8((b) + 16), b2 = vld1q_u8((b) + 32), b3 = vld1q_u8((b) + 48), \
                         b4 = vld1q_u8((b) + 64), b5 = vld1q_u8((b) + 80), b6 = vld1q_u8((b) + 96), b7 = vld1q_u8((b) + 112); \
        S = vaddq_u32(vdotq_u32(vdotq_u32(vdotq_u32(vdotq_u32(z, a0, b0), a2, b2), a4, b4), a6, b6), \
                      vdotq_u32(vdotq_u32(vdotq_u32(vdotq_u32(z, a1, b1), a3, b3), a5, b5), a7, b7)); \
        T = vaddq_u32(vdotq_u32(vdotq_u32(vdotq_u32(vdotq_u32(z, c0, b0), c2, b2), c4, b4), c6, b6), \
                      vdotq_u32(vdotq_u32(vdotq_u32(vdotq_u32(z, c1, b1), c3, b3), c5, b5), c7, b7)); } while (0)
    for (; j + 4 <= m; j += 4) {
        const uint8_t *b = B + (size_t)j * DLEN;
        uint32x4_t s0, s1, s2, s3, t0, t1, t2, t3;
        DOT2(b, s0, t0); DOT2(b + DLEN, s1, t1); DOT2(b + 2 * DLEN, s2, t2); DOT2(b + 3 * DLEN, s3, t3);
        int32x4_t v = vreinterpretq_s32_u32(vpaddq_u32(vpaddq_u32(s0, s1), vpaddq_u32(s2, s3)));
        int32x4_t u = vreinterpretq_s32_u32(vpaddq_u32(vpaddq_u32(t0, t1), vpaddq_u32(t2, t3)));
        int32x4_t b4 = vld1q_s32(cb + j), c4v = vld1q_s32(cs + j), i4 = vld1q_s32(ci + j);
        c4v = vmaxq_s32(c4v, vminq_s32(v, b4)); i4 = vbslq_s32(vcgtq_s32(v, b4), vi, i4); b4 = vmaxq_s32(v, b4);     /* row i */
        c4v = vmaxq_s32(c4v, vminq_s32(u, b4)); i4 = vbslq_s32(vcgtq_s32(u, b4), vk, i4); b4 = vmaxq_s32(u, b4);     /* row i + 1 */
        vst1q_s32(cs + j, c4v); vst1q_s32(ci + j, i4); vst1q_s32(cb + j, b4);
        lc = vmaxq_s32(lc, vminq_s32(v, lb)); lx = vbslq_s32(vcgtq_s32(v, lb), jv, lx); lb = vmaxq_s32(v, lb);
        mc = vmaxq_s32(mc, vminq_s32(u, mb)); mx = vbslq_s32(vcgtq_s32(u, mb), jv, mx); mb = vmaxq_s32(u, mb);
        jv = vaddq_s32(jv, four);
    }
    int32_t bb[2][4], cc[2][4], xx[2][4], best[2] = {-1, -1}, second[2] = {-1, -1}; int at[2] = {0, 0};
    vst1q_s32(bb[0], lb); vst1q_s32(cc[0], lc); vst1q_s32(xx[0], lx); vst1q_s32(bb[1], mb); vst1q_s32(cc[1], mc); vst1q_s32(xx[1], mx);
    for (int r = 0; r < 2; r++)
        for (int l = 0; l < 4; l++) {
            if (bb[r][l] > best[r] || (bb[r][l] == best[r] && xx[r][l] < at[r])) { if (best[r] > second[r]) second[r] = best[r]; best[r] = bb[r][l]; at[r] = xx[r][l]; }
            else if (bb[r][l] > second[r]) second[r] = bb[r][l];
            if (cc[r][l] > second[r]) second[r] = cc[r][l];
        }
    for (; j < m; j++) {
        uint32x4_t s, t; DOT2(B + (size_t)j * DLEN, s, t);
        int32_t val[2] = {(int32_t)vaddvq_u32(s), (int32_t)vaddvq_u32(t)};
        for (int r = 0; r < 2; r++) {
            int32_t v = val[r], cur = cb[j];
            if (v > cur) { cs[j] = cur; cb[j] = v; ci[j] = i + r; } else if (v > cs[j]) cs[j] = v;
            if (v > best[r]) { second[r] = best[r]; best[r] = v; at[r] = j; } else if (v > second[r]) second[r] = v;
        }
    }
#undef DOT2
    rbest[0] = best[0]; rsecond[0] = second[0]; rindex[0] = at[0];
    rbest[1] = best[1]; rsecond[1] = second[1]; rindex[1] = at[1];
}
#endif

/* matches of one pair, written as (i, j) with ascending i; returns their number.  w: scratch of 4 m + 3 n ints */
static int match_one(const uint8_t *A, int n, const uint8_t *B, int m, double ratio, double scale2, int32_t *out, int32_t *w)
{
    if (n < 2 || m < 2) return 0;
    int32_t *restrict v = w, *restrict cb = w + m, *restrict cs = w + 2 * m, *restrict ci = w + 3 * m;
    int32_t *ri = w + 4 * m, *rb = ri + n, *rs = rb + n;
    for (int j = 0; j < m; j++) { cb[j] = -1; cs[j] = -1; ci[j] = 0; }
#if defined(__ARM_FEATURE_DOTPROD)
    (void)v;
    int i = 0;
    for (; i + 2 <= n; i += 2) row_step2(A + (size_t)i * DLEN, B, m, i, cb, cs, ci, rb + i, rs + i, ri + i);
    for (; i < n; i++) row_step(A + (size_t)i * DLEN, B, m, i, cb, cs, ci, rb + i, rs + i, ri + i);
#else
    for (int i = 0; i < n; i++) {
        row_dots(A + (size_t)i * DLEN, B, m, v);
        int32_t best = -1;
        for (int j = 0; j < m; j++) {                       /* columns: best, second best, row of the best */
            int32_t x = v[j], b = cb[j], c = cs[j];
            int gt = x > b;
            int32_t lo = gt ? b : x;
            cs[j] = lo > c ? lo : c;
            cb[j] = gt ? x : b;
            ci[j] = gt ? i : ci[j];
            best = x > best ? x : best;
        }
        int at = 0;
        while (v[at] != best) at++;                         /* first column with the best value */
        int32_t second = -1;
        for (int j = 0; j < at; j++) second = v[j] > second ? v[j] : second;
        for (int j = at + 1; j < m; j++) second = v[j] > second ? v[j] : second;
        ri[i] = at; rb[i] = best; rs[i] = second;
    }
#endif
    int k = 0;
    for (int i = 0; i < n; i++) {
        int j = ri[i];
        if (ci[j] != i) continue;
        double d1 = 2 - 2 * (rb[i] / scale2), d2 = 2 - 2 * (rs[i] / scale2), e1 = 2 - 2 * (cb[j] / scale2), e2 = 2 - 2 * (cs[j] / scale2);
        double r12 = sqrt(d1 > 1e-12 ? d1 : 1e-12) / sqrt(d2 > 1e-12 ? d2 : 1e-12);
        double r21 = sqrt(e1 > 1e-12 ? e1 : 1e-12) / sqrt(e2 > 1e-12 ? e2 : 1e-12);
        if (r12 < ratio || r21 < ratio) { out[2 * k] = i; out[2 * k + 1] = j; k++; }
    }
    return k;
}

typedef struct {
    const uint8_t *desc; const int32_t *off, *cnt, *pi, *pj, *out_off; int32_t *out, *out_n;
    int npairs, maxn, failed; int next; double ratio, scale2;
} match_job;

static void *match_worker(void *arg)
{
    match_job *q = (match_job *)arg;
    int32_t *w = (int32_t *)malloc(sizeof(int32_t) * 7 * (size_t)(q->maxn > 0 ? q->maxn : 1));
    if (!w) { __atomic_store_n(&q->failed, 1, __ATOMIC_RELAXED); return NULL; }
    for (;;) {
        int p = __atomic_fetch_add(&q->next, 1, __ATOMIC_RELAXED);
        if (p >= q->npairs) break;
        int i = q->pi[p], j = q->pj[p];
        q->out_n[p] = match_one(q->desc + (size_t)q->off[i] * DLEN, q->cnt[i], q->desc + (size_t)q->off[j] * DLEN, q->cnt[j],
                                q->ratio, q->scale2, q->out + 2 * (size_t)q->out_off[p], w);
    }
    free(w);
    return NULL;
}

/* desc: all descriptors (rows of 128 uint8); photo i owns rows off[i] .. off[i] + cnt[i].  Pair p = (pi[p], pj[p])
 * writes its matches at out[2 out_off[p] ..] (room for min(cnt) of them) and their number to out_n[p].
 * Returns 0, or 1 if a thread could not get its scratch memory (the caller then uses the numpy code). */
int match_pairs(const uint8_t *desc, const int32_t *off, const int32_t *cnt, const int32_t *pi, const int32_t *pj, int npairs,
                double ratio, double scale2, const int32_t *out_off, int32_t *out, int32_t *out_n, int threads)
{
    match_job q = {desc, off, cnt, pi, pj, out_off, out, out_n, npairs, 0, 0, 0, ratio, scale2};
    for (int p = 0; p < npairs; p++) {
        if (cnt[pi[p]] > q.maxn) q.maxn = cnt[pi[p]];
        if (cnt[pj[p]] > q.maxn) q.maxn = cnt[pj[p]];
    }
    if (threads > 16) threads = 16;
    if (threads > npairs) threads = npairs;
    pthread_t th[16]; int started = 0;
    for (int t = 1; t < threads; t++)
        if (pthread_create(&th[started], NULL, match_worker, &q) == 0) started++;
    match_worker(&q);                                       /* this thread works too */
    for (int t = 0; t < started; t++) pthread_join(th[t], NULL);
    return q.failed;
}

/* ---------------------------------------------------------------- guided matching, all pairs in one call
 * The same guided() for every pair, on threads of this library (the pairs are independent). */
typedef struct {
    const double *const *xy; const float *const *de; const int32_t *n; const int *const *st; const int *const *it;
    const int32_t *pi, *pj, *out_off; const double *M; int *oi, *oj; int32_t *out_m;
    int nx, ny, npairs, next; double f, cx, cy, W, Ht, rad, min_sim;
} guided_job;

static void *guided_worker(void *arg)
{
    guided_job *q = (guided_job *)arg;
    for (;;) {
        int p = __atomic_fetch_add(&q->next, 1, __ATOMIC_RELAXED);
        if (p >= q->npairs) break;
        int i = q->pi[p], j = q->pj[p];
        q->out_m[p] = guided(q->xy[i], q->de[i], q->n[i], q->xy[j], q->de[j], q->n[j], q->st[j], q->it[j], q->nx, q->ny,
                             q->M + 9 * (size_t)p, q->f, q->cx, q->cy, q->W, q->Ht, q->rad, q->min_sim,
                             q->oi + q->out_off[p], q->oj + q->out_off[p]);
    }
    return NULL;
}

/* xy, de, st, it: one pointer per photo (its points, descriptors and grid); pair p = (pi[p], pj[p]) with the
 * rotation M[9 p ..] writes its matches at oi/oj[out_off[p] ..] (room for n[pj[p]]) and their number to out_m[p]. */
void guided_pairs(const double *const *xy, const float *const *de, const int32_t *n, const int *const *st, const int *const *it,
                  int nx, int ny, const int32_t *pi, const int32_t *pj, int npairs, const double *M, double f, double cx, double cy,
                  double W, double Ht, double rad, double min_sim, const int32_t *out_off, int *oi, int *oj, int32_t *out_m, int threads)
{
    guided_job q = {xy, de, n, st, it, pi, pj, out_off, M, oi, oj, out_m, nx, ny, npairs, 0, f, cx, cy, W, Ht, rad, min_sim};
    if (threads > 16) threads = 16;
    if (threads > npairs) threads = npairs;
    pthread_t th[16]; int started = 0;
    for (int t = 1; t < threads; t++)
        if (pthread_create(&th[started], NULL, guided_worker, &q) == 0) started++;
    guided_worker(&q);
    for (int t = 0; t < started; t++) pthread_join(th[t], NULL);
}

/* ---------------------------------------------------------------- a small thread pool: fn(ctx, index) for index 0 .. n-1 */
typedef void (*task_fn)(void *ctx, int index);
typedef struct { task_fn fn; void *ctx; int n, next; } pool_job;

static void *pool_worker(void *arg)
{
    pool_job *q = (pool_job *)arg;
    for (;;) {
        int k = __atomic_fetch_add(&q->next, 1, __ATOMIC_RELAXED);
        if (k >= q->n) break;
        q->fn(q->ctx, k);
    }
    return NULL;
}

static void parallel_for(task_fn fn, void *ctx, int n, int threads)
{
    pool_job q = {fn, ctx, n, 0};
    if (threads > 16) threads = 16;
    if (threads > n) threads = n;
    pthread_t th[16]; int started = 0;
    for (int t = 1; t < threads; t++)
        if (pthread_create(&th[started], NULL, pool_worker, &q) == 0) started++;
    pool_worker(&q);
    for (int t = 0; t < started; t++) pthread_join(th[t], NULL);
}

/* ---------------------------------------------------------------- photometric gains: overlap sums of all photo pairs
 * render.estimate_gains in one call.  Every photo is resampled into its part of a small ERP (rows v0..v1, columns
 * c0..c1) from its smoothed version, with the same 1/32 pixel sample positions as cv2.remap; then every pair of
 * photos adds up its common pixels (weight cos(latitude)). */
#define PW 864
#define PH 648
typedef struct {
    int m, W, H; const float *R; float f, nf; const float *const *small; const float *const *bad; const int32_t *box;
    const float *dirs, *coslat; float **col; uint8_t **msk; double *wsum, *si, *sj; int failed;
} gain_job;

static void gain_layer(void *ctx, int a)
{
    gain_job *q = (gain_job *)ctx;
    const int32_t *bx = q->box + 4 * a; int v0 = bx[0], v1 = bx[1], c0 = bx[2], c1 = bx[3], h = v1 - v0, w = c1 - c0;
    if (h <= 0 || w <= 0) return;
    float *col = (float *)malloc(sizeof(float) * 3 * (size_t)h * w); uint8_t *mk = (uint8_t *)malloc((size_t)h * w);
    if (!col || !mk) { free(col); free(mk); __atomic_store_n(&q->failed, 1, __ATOMIC_RELAXED); return; }
    q->col[a] = col; q->msk[a] = mk;
    const float *R = q->R + 9 * a, *S = q->small[a], *B = q->bad[a];
    const float cxf = (float)((PW - 1) / 2.0), cyf = (float)((PH - 1) / 2.0);
    for (int v = 0; v < h; v++) {
        const float *d = q->dirs + ((size_t)(v0 + v) * q->W + c0) * 3;
        float *o = col + (size_t)v * w * 3; uint8_t *k = mk + (size_t)v * w;
        for (int c = 0; c < w; c++, d += 3, o += 3) {
            float px = d[0] * R[0] + d[1] * R[3] + d[2] * R[6], py = d[0] * R[1] + d[1] * R[4] + d[2] * R[7], z = d[0] * R[2] + d[1] * R[5] + d[2] * R[8];
            k[c] = 0;
            if (!(z > 0.05f)) continue;
            float x = q->f * px / z + cxf, y = q->nf * py / z + cyf;
            if (!(x > 3 && x < PW - 4 && y > 3 && y < PH - 4)) continue;
            int sx = (int)lrintf(x * 32.f), sy = (int)lrintf(y * 32.f), ix = sx >> 5, iy = sy >> 5;
            float ax = (float)(sx & 31) * (1.f / 32), ay = (float)(sy & 31) * (1.f / 32);
            float w00 = (1.f - ay) * (1.f - ax), w01 = (1.f - ay) * ax, w10 = ay * (1.f - ax), w11 = ay * ax;
            const float *b = B + (size_t)iy * PW + ix;
            if (!(b[0] * w00 + b[1] * w01 + b[PW] * w10 + b[PW + 1] * w11 < 0.01f)) continue;
            const float *s = S + ((size_t)iy * PW + ix) * 3;
            for (int ch = 0; ch < 3; ch++) o[ch] = s[ch] * w00 + s[3 + ch] * w01 + s[3 * PW + ch] * w10 + s[3 * PW + 3 + ch] * w11;
            k[c] = 1;
        }
    }
}

static void gain_pair(void *ctx, int p)
{
    gain_job *q = (gain_job *)ctx;
    int a = 0, rest = p;                                    /* p-th pair (a, b), a < b, in the order of nested loops */
    while (rest >= q->m - 1 - a) { rest -= q->m - 1 - a; a++; }
    int b = a + 1 + rest;
    const int32_t *A = q->box + 4 * a, *Bx = q->box + 4 * b;
    int v0 = A[0] > Bx[0] ? A[0] : Bx[0], v1 = A[1] < Bx[1] ? A[1] : Bx[1], c0 = A[2] > Bx[2] ? A[2] : Bx[2], c1 = A[3] < Bx[3] ? A[3] : Bx[3];
    q->wsum[p] = -1;
    if (v1 - v0 < 4 || c1 <= c0 || !q->col[a] || !q->col[b]) return;
    int wa = A[3] - A[2], wb = Bx[3] - Bx[2];
    double ws = 0, sa[3] = {0, 0, 0}, sb[3] = {0, 0, 0};
    for (int v = v0; v < v1; v++) {
        const uint8_t *ma = q->msk[a] + (size_t)(v - A[0]) * wa + (c0 - A[2]), *mb = q->msk[b] + (size_t)(v - Bx[0]) * wb + (c0 - Bx[2]);
        const float *ca = q->col[a] + ((size_t)(v - A[0]) * wa + (c0 - A[2])) * 3, *cb = q->col[b] + ((size_t)(v - Bx[0]) * wb + (c0 - Bx[2])) * 3;
        double cl = q->coslat[v], n = 0, ra[3] = {0, 0, 0}, rb[3] = {0, 0, 0};
        for (int c = 0; c < c1 - c0; c++)
            if (ma[c] & mb[c]) {
                n += 1;
                for (int ch = 0; ch < 3; ch++) { ra[ch] += ca[3 * c + ch]; rb[ch] += cb[3 * c + ch]; }
            }
        ws += n * cl;
        for (int ch = 0; ch < 3; ch++) { sa[ch] += ra[ch] * cl; sb[ch] += rb[ch] * cl; }
    }
    if (ws < 150) return;
    q->wsum[p] = ws;
    for (int ch = 0; ch < 3; ch++) { q->si[3 * p + ch] = sa[ch]; q->sj[3 * p + ch] = sb[ch]; }
}

/* m photos: R (m x 9 floats, row-major rotations), small / bad (per photo: 648 x 864 x 3 and 648 x 864 floats),
 * box (m x 4: v0, v1, c0, c1), dirs (H x W x 3 unit vectors of the ERP pixels), coslat (H).  For pair p = (a, b),
 * a < b: wsum[p] (-1: no usable overlap), si / sj [3 p ..] = weighted colour sums of a and b.  Returns 1 on failure. */
int gain_sums(int m, const float *R, double f, const float *const *small, const float *const *bad, const int32_t *box,
              const float *dirs, const float *coslat, int W, int H, double *wsum, double *si, double *sj, int threads)
{
    gain_job q = {m, W, H, R, (float)f, (float)(-f), small, bad, box, dirs, coslat, NULL, NULL, wsum, si, sj, 0};
    q.col = (float **)calloc((size_t)m, sizeof(float *)); q.msk = (uint8_t **)calloc((size_t)m, sizeof(uint8_t *));
    if (!q.col || !q.msk) { free(q.col); free(q.msk); return 1; }
    parallel_for(gain_layer, &q, m, threads);
    if (!q.failed) parallel_for(gain_pair, &q, m * (m - 1) / 2, threads);
    for (int a = 0; a < m; a++) { free(q.col[a]); free(q.msk[a]); }
    free(q.col); free(q.msk);
    return q.failed;
}

/* ---------------------------------------------------------------- photo preparation (render.prep_photo + the masks of gain_inputs)
 * One pass over a 648 x 864 BGR photo: lin = value / vignetting, sat = some channel >= 250, dark = all lin < 12. */
void prep_photo(const uint8_t *restrict img, const float *restrict vig, float *restrict lin, uint8_t *restrict sat, uint8_t *restrict dark, int npix)
{
    for (int p = 0; p < npix; p++) {
        const uint8_t *s = img + 3 * (size_t)p; float *o = lin + 3 * (size_t)p; float v = vig[p];
        uint8_t mx = s[0] > s[1] ? s[0] : s[1]; mx = mx > s[2] ? mx : s[2];
        o[0] = (float)s[0] / v; o[1] = (float)s[1] / v; o[2] = (float)s[2] / v;
        float fm = o[0] > o[1] ? o[0] : o[1]; fm = fm > o[2] ? fm : o[2];
        sat[p] = mx >= 250; dark[p] = fm < 12.f;
    }
}

/* ---------------------------------------------------------------- push-pull fill (render.fill_pushpull with fill_only)
 * The same pyramid: 2x2 means down (horizontal wrap through a pad of W/4 on both sides), bilinear x2 up with a
 * blend by the weight at every level but the finest; the result is the up-sampled second level. */
static void up2(const float *restrict in, int h, int w, float *restrict out, int x0, int x1)
{   /* out: (2h) x (x1 - x0), columns x0 .. x1 of the 2w wide up-sampled image; pixel centres as in cv2.resize */
    for (int y = 0; y < 2 * h; y++) {
        int ya = y / 2, yb = (y & 1) ? ya + 1 : ya - 1;
        if (yb < 0) yb = 0;
        if (yb >= h) yb = h - 1;
        const float *ra = in + (size_t)ya * w, *rb = in + (size_t)yb * w; float *o = out + (size_t)y * (x1 - x0);
        for (int x = x0; x < x1; x++) {
            int xa = x / 2, xb = (x & 1) ? xa + 1 : xa - 1;
            if (xb < 0) xb = 0;
            if (xb >= w) xb = w - 1;
            float top = 0.75f * ra[xa] + 0.25f * ra[xb], bot = 0.75f * rb[xa] + 0.25f * rb[xb];
            o[x - x0] = 0.75f * top + 0.25f * bot;
        }
    }
}

typedef void (*level1_fn)(void *ctx, float *a, float *b, int h1, int w1, int W, int pad);
typedef struct { const float *val, *wgt; } plain_ctx;

static void level1_plain(void *ctx, float *A1, float *B1, int h1, int w1, int W, int pad)
{
    const plain_ctx *q = (const plain_ctx *)ctx;
    for (int y = 0; y < h1; y++) {
        const float *v0 = q->val + (size_t)(2 * y) * W, *v1 = v0 + W, *g0 = q->wgt + (size_t)(2 * y) * W, *g1 = g0 + W;
        float *a = A1 + (size_t)y * w1, *b = B1 + (size_t)y * w1;
        for (int x = 0; x < w1; x++) {
            int s = 2 * x - pad; if (s < 0) s += W; else if (s >= W) s -= W;
            a[x] = (v0[s] * g0[s] + v0[s + 1] * g0[s + 1] + v1[s] * g1[s] + v1[s + 1] * g1[s + 1]) * 0.25f;
            b[x] = (g0[s] + g0[s + 1] + g1[s] + g1[s + 1]) * 0.25f;
        }
    }
}

/* the fill of one colour ratio (render.finish ratio_fill): value = num / max(den, 1e-3) where both channels are known
 * and den is above thr, weight = that mask; built straight into the second pyramid level, no full-size arrays */
typedef struct { const float *num, *den; const uint8_t *kn, *kd; double thr; } ratio_ctx;

static void level1_ratio(void *ctx, float *A1, float *B1, int h1, int w1, int W, int pad)
{
    const ratio_ctx *q = (const ratio_ctx *)ctx;
    for (int y = 0; y < h1; y++) {
        float *a = A1 + (size_t)y * w1, *b = B1 + (size_t)y * w1;
        for (int x = 0; x < w1; x++) {
            int s = 2 * x - pad; if (s < 0) s += W; else if (s >= W) s -= W;
            float v[4], g[4];
            for (int t = 0; t < 4; t++) {
                size_t k = (size_t)(2 * y + (t >> 1)) * W + s + (t & 1);
                float d = q->den[k];
                g[t] = (q->kn[k] && q->kd[k] && (double)d > q->thr) ? 1.f : 0.f;
                v[t] = g[t] != 0.f ? q->num[k] / (d > 1e-3f ? d : 1e-3f) : 0.f;
            }
            a[x] = (v[0] * g[0] + v[1] * g[1] + v[2] * g[2] + v[3] * g[3]) * 0.25f;
            b[x] = (g[0] + g[1] + g[2] + g[3]) * 0.25f;
        }
    }
}

static int pushpull_core(level1_fn build, void *ctx, int H, int W, double thr, float *out)
{
    int pad = W / 4, Wp = W + 2 * pad, NL = 0, h = H, w = Wp;
    if (W % 4 || pad % 2) return 1;
    while ((h < w ? h : w) > 8) { if (h % 2 || w % 2) return 1; h /= 2; w /= 2; NL++; }
    if (NL < 1 || NL > 20) return 1;
    float *A[21] = {0}, *B[21] = {0}; int ok = 1;
    for (int l = 1; l <= NL; l++) {
        size_t n = (size_t)(H >> l) * (Wp >> l);
        A[l] = (float *)malloc(sizeof(float) * n); B[l] = (float *)malloc(sizeof(float) * n);
        if (!A[l] || !B[l]) ok = 0;
    }
    float *cur = NULL, *up = NULL;
    if (ok) { cur = (float *)malloc(sizeof(float) * (size_t)(H / 2) * (Wp / 2)); up = (float *)malloc(sizeof(float) * (size_t)(H / 2) * (Wp / 2)); ok = cur && up; }
    if (ok) {
        build(ctx, A[1], B[1], H / 2, Wp / 2, W, pad);
    for (int l = 2; l <= NL; l++) {
            int hl = H >> l, wl = Wp >> l, wq = wl * 2;
            for (int y = 0; y < hl; y++)
                for (int x = 0; x < wl; x++) {
                    const float *p = A[l - 1] + (size_t)(2 * y) * wq + 2 * x, *r = B[l - 1] + (size_t)(2 * y) * wq + 2 * x;
                    A[l][(size_t)y * wl + x] = (p[0] + p[1] + p[wq] + p[wq + 1]) * 0.25f;
                    B[l][(size_t)y * wl + x] = (r[0] + r[1] + r[wq] + r[wq + 1]) * 0.25f;
                }
        }
        int hl = H >> NL, wl = Wp >> NL; size_t n = (size_t)hl * wl; double sa = 0, sb = 0; int empty = 0;
        for (size_t k = 0; k < n; k++) { sa += A[NL][k]; sb += B[NL][k]; if (B[NL][k] <= 1e-6f) empty = 1; }
        float mean = (float)(sa / (sb > 1e-6 ? sb : 1e-6));
        for (size_t k = 0; k < n; k++) cur[k] = B[NL][k] <= 1e-6f && empty ? mean : A[NL][k] / (B[NL][k] > 1e-6f ? B[NL][k] : 1e-6f);
        for (int l = NL - 1; l >= 1; l--) {
            hl = H >> l; wl = Wp >> l; n = (size_t)hl * wl;
            up2(cur, hl / 2, wl / 2, up, 0, wl);
            for (size_t k = 0; k < n; k++) {
                float b = B[l][k], al = (float)(b / thr); al = al < 0 ? 0 : (al > 1 ? 1 : al);
                cur[k] = al * (A[l][k] / (b > 1e-6f ? b : 1e-6f)) + (1 - al) * up[k];
            }
        }
        up2(cur, H / 2, Wp / 2, out, pad, pad + W);
    }
    for (int l = 1; l <= NL; l++) { free(A[l]); free(B[l]); }
    free(cur); free(up);
    return !ok;
}

/* val, wgt, out: H x W floats.  Returns 1 if the sizes do not halve evenly (the caller then uses the numpy code). */
int pushpull_fill(const float *val, const float *wgt, int H, int W, double thr, float *out)
{
    plain_ctx q = {val, wgt};
    return pushpull_core(level1_plain, &q, H, W, thr, out);
}

/* number of pixels where both channels are known and den > thr */
long ratio_count(const float *den, const uint8_t *kn, const uint8_t *kd, long n, double thr)
{
    long c = 0;
    for (long k = 0; k < n; k++) c += (kn[k] && kd[k] && (double)den[k] > thr);
    return c;
}

int ratio_fill(const float *num, const float *den, const uint8_t *kn, const uint8_t *kd, int H, int W, double mask_thr, double thr, float *out)
{
    ratio_ctx q = {num, den, kn, kd, mask_thr};
    return pushpull_core(level1_ratio, &q, H, W, thr, out);
}

/* ---------------------------------------------------------------- final image: uint8(clip(x * scale + 0.5, 0, 255)) in one pass
 * (the same single-precision steps as the numpy expression in stitch.run) */
typedef struct { const float *x; uint8_t *o; float scale; long n, chunk; } u8_job;

static void u8_part(void *ctx, int k)
{
    u8_job *q = (u8_job *)ctx;
    long a = k * q->chunk, b = a + q->chunk < q->n ? a + q->chunk : q->n;
    for (long i = a; i < b; i++) {
        float v = q->x[i] * q->scale;
        v = v + 0.5f;
        v = v < 0.f ? 0.f : (v > 255.f ? 255.f : v);
        q->o[i] = (uint8_t)v;
    }
}

void to_u8(const float *x, long n, double scale, uint8_t *o, int threads)
{
    u8_job q = {x, o, (float)scale, n, (n + threads - 1) / (threads > 0 ? threads : 1)};
    if (q.chunk < 1) q.chunk = 1;
    parallel_for(u8_part, &q, (int)((n + q.chunk - 1) / q.chunk), threads);
}

/* ---------------------------------------------------------------- the PNG file of the final image
 * x: H x W x 3 float32 in B, G, R order.  buf receives a complete PNG file (8-bit RGB): filter 0 on every row and one
 * stored (uncompressed) deflate block per row, so that the rows can be produced by several threads straight into
 * their place.  Pixel values: exactly the steps of to_u8.  Returns the size of the file, 0 if the image does not
 * fit this layout.  buf must hold png_size(H, W) bytes. */
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
static uint32_t crc32_ieee(uint32_t crc, const uint8_t *p, size_t n)
{
    crc = ~crc;
#if defined(__ARM_FEATURE_CRC32)
    for (; n >= 8; p += 8, n -= 8) { uint64_t v; memcpy(&v, p, 8); crc = __crc32d(crc, v); }
    for (; n; p++, n--) crc = __crc32b(crc, *p);
#else
    static uint32_t tab[256]; static int ready = 0;
    if (!ready) {
        for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1; tab[i] = c; }
        ready = 1;
    }
    for (; n; p++, n--) crc = tab[(crc ^ *p) & 0xff] ^ (crc >> 8);
#endif
    return ~crc;
}

static void be32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16); p[2] = (uint8_t)(v >> 8); p[3] = (uint8_t)v; }

#define ADLER_BASE 65521u
static uint32_t adler_row(const uint8_t *d, size_t n)
{   /* Adler-32 of one row on its own (start value 1); blocks of 4096 bytes keep the weighted sum inside 32 bits */
    uint32_t a = 1, b = 0;
    while (n) {
        uint32_t m = n > 4096 ? 4096 : (uint32_t)n, s = 0, w = 0;
        for (uint32_t i = 0; i < m; i++) { s += d[i]; w += (m - i) * (uint32_t)d[i]; }
        b = (uint32_t)((b + (uint64_t)m * a + w) % ADLER_BASE); a = (a + s) % ADLER_BASE;
        d += m; n -= m;
    }
    return (b << 16) | a;
}

long png_size(int H, int W) { return 8 + 25 + 12 + 2 + (long)H * (5 + 1 + 3 * (long)W) + 4 + 12; }

typedef struct { const float *x; uint8_t *rows; uint32_t *adler; float scale; int H, W, per; } png_job;

static void png_part(void *ctx, int k)
{
    png_job *q = (png_job *)ctx;
    int r0 = k * q->per, r1 = r0 + q->per < q->H ? r0 + q->per : q->H, W = q->W;
    size_t rb = 1 + 3 * (size_t)W;
    for (int r = r0; r < r1; r++) {
        uint8_t *o = q->rows + (size_t)r * (5 + rb);
        o[0] = (r == q->H - 1); o[1] = (uint8_t)(rb & 0xff); o[2] = (uint8_t)(rb >> 8); o[3] = (uint8_t)(~rb & 0xff); o[4] = (uint8_t)((~rb >> 8) & 0xff);
        o[5] = 0;                               /* filter type 0 */
        const float *s = q->x + (size_t)r * 3 * W; uint8_t *d = o + 6;
        for (int j = 0; j < W; j++)
            for (int c = 0; c < 3; c++) {       /* B G R -> R G B */
                float v = s[3 * j + 2 - c] * q->scale;
                v = v + 0.5f;
                v = v < 0.f ? 0.f : (v > 255.f ? 255.f : v);
                d[3 * j + c] = (uint8_t)v;
            }
        q->adler[r] = adler_row(o + 5, rb);
    }
}

long png_rgb(const float *x, int H, int W, double scale, uint8_t *buf, int threads)
{
    size_t rb = 1 + 3 * (size_t)W;
    if (H < 1 || W < 1 || rb > 65535) return 0;
    uint32_t *ad = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)H);
    if (!ad) return 0;
    static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    uint8_t *p = buf;
    memcpy(p, sig, 8); p += 8;
    be32(p, 13); memcpy(p + 4, "IHDR", 4); be32(p + 8, (uint32_t)W); be32(p + 12, (uint32_t)H);
    p[16] = 8; p[17] = 2; p[18] = 0; p[19] = 0; p[20] = 0;             /* 8 bit, RGB, deflate, no filter method, no interlace */
    be32(p + 21, crc32_ieee(0, p + 4, 17)); p += 25;
    size_t zlen = 2 + (size_t)H * (5 + rb) + 4;
    be32(p, (uint32_t)zlen); memcpy(p + 4, "IDAT", 4);
    uint8_t *z = p + 8;
    z[0] = 0x78; z[1] = 0x01;                                          /* zlib header: deflate, 32K window, no preset */
    if (threads < 1) threads = 1;
    png_job q = {x, z + 2, ad, (float)scale, H, W, (H + threads - 1) / threads};
    parallel_for(png_part, &q, (H + q.per - 1) / q.per, threads);
    uint32_t a = 1, b = 0;                                             /* Adler-32 of all rows from the Adler-32 of each */
    for (int r = 0; r < H; r++) {
        uint32_t a2 = ad[r] & 0xffff, b2 = ad[r] >> 16;
        b = (uint32_t)((b + b2 + (uint64_t)(rb % ADLER_BASE) * (a + ADLER_BASE - 1)) % ADLER_BASE);
        a = (a + a2 + ADLER_BASE - 1) % ADLER_BASE;
    }
    free(ad);
    be32(z + zlen - 4, (b << 16) | a);
    be32(z + zlen, crc32_ieee(0, p + 4, 4 + zlen)); p = z + zlen + 4;
    be32(p, 0); memcpy(p + 4, "IEND", 4); be32(p + 8, crc32_ieee(0, p + 4, 4)); p += 12;
    return (long)(p - buf);
}

/* ---------------------------------------------------------------- linear sum assignment (rows <= columns)
 * The shortest augmenting path algorithm of scipy.optimize.linear_sum_assignment (Crouse 2016), step for step,
 * including which of several equally good columns is taken: the result is scipy's result.  With it scipy does
 * not have to be imported at all (about 0.3 s of import in the background, 1.5 s when its files are not cached).
 * cost: nr x nc, row-major.  col4row[i] = column of row i.  Returns 0, or 1 if no assignment exists / no memory. */
int lsap(int nr, int nc, const double *cost, int *col4row)
{
    if (nr > nc || nr < 0) return 1;
    if (nr == 0) return 0;
    double *u = (double *)calloc((size_t)nr, sizeof(double)), *v = (double *)calloc((size_t)nc, sizeof(double));
    double *sp = (double *)malloc(sizeof(double) * (size_t)nc);
    int *path = (int *)malloc(sizeof(int) * (size_t)nc), *row4col = (int *)malloc(sizeof(int) * (size_t)nc), *remaining = (int *)malloc(sizeof(int) * (size_t)nc);
    char *SR = (char *)malloc((size_t)nr), *SC = (char *)malloc((size_t)nc);
    int bad = !(u && v && sp && path && row4col && remaining && SR && SC);
    if (!bad) {
        for (int j = 0; j < nc; j++) { path[j] = -1; row4col[j] = -1; }
        for (int i = 0; i < nr; i++) col4row[i] = -1;
        for (int cur = 0; cur < nr && !bad; cur++) {
            double minVal = 0;
            int num_remaining = nc, sink = -1, i = cur;
            for (int it = 0; it < nc; it++) remaining[it] = nc - it - 1;
            memset(SR, 0, (size_t)nr); memset(SC, 0, (size_t)nc);
            for (int j = 0; j < nc; j++) sp[j] = INFINITY;
            while (sink == -1) {
                int index = -1; double lowest = INFINITY;
                SR[i] = 1;
                for (int it = 0; it < num_remaining; it++) {
                    int j = remaining[it];
                    double r = minVal + cost[(size_t)i * nc + j] - u[i] - v[j];
                    if (r < sp[j]) { path[j] = i; sp[j] = r; }
                    if (sp[j] < lowest || (sp[j] == lowest && row4col[j] == -1)) { lowest = sp[j]; index = it; }
                }
                minVal = lowest;
                if (minVal == INFINITY) { bad = 1; break; }
                int j = remaining[index];
                if (row4col[j] == -1) sink = j; else i = row4col[j];
                SC[j] = 1;
                remaining[index] = remaining[--num_remaining];
            }
            if (bad) break;
            u[cur] += minVal;
            for (int k = 0; k < nr; k++) if (SR[k] && k != cur) u[k] += minVal - sp[col4row[k]];
            for (int j = 0; j < nc; j++) if (SC[j]) v[j] -= minVal - sp[j];
            int j = sink;
            for (;;) {
                int k = path[j];
                row4col[j] = k;
                int t = col4row[k]; col4row[k] = j; j = t;
                if (k == cur) break;
            }
        }
    }
    free(u); free(v); free(sp); free(path); free(row4col); free(remaining); free(SR); free(SC);
    return bad;
}

/* ---------------------------------------------------------------- two neighbouring order statistics of the known values
 * The k-th and (k+1)-th smallest of x[i] with known[i] (k from 0), without sorting or copying: two counting
 * passes over the bit patterns (for floats >= 0 the order of the bits is the order of the values).
 * Returns the number of known values; lo/hi are set when k + 1 < that number.  Negative or NaN values: returns -1. */
long kth_pair(const float *x, const uint8_t *known, long n, long k, float *lo, float *hi)
{
    static const int SH = 16;
    long *hist = (long *)calloc(1 << 16, sizeof(long)), cnt = 0;
    if (!hist) return -1;
    for (long i = 0; i < n; i++)
        if (known[i]) {
            uint32_t b; memcpy(&b, x + i, 4);
            if (b >> 31 || (b & 0x7f800000u) == 0x7f800000u) { if (x[i] != 0.f) { free(hist); return -1; } b = 0; }
            hist[b >> SH]++; cnt++;
        }
    if (k < 0 || k + 1 >= cnt) { free(hist); return cnt; }
    float res[2];
    for (int w = 0; w < 2; w++) {
        long target = k + w, acc = 0; int bin = 0;
        while (acc + hist[bin] <= target) acc += hist[bin++];
        long m = hist[bin], r = target - acc;           /* r-th smallest inside this bin */
        uint32_t *v = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)m); long c = 0;
        if (!v) { free(hist); return -1; }
        for (long i = 0; i < n; i++)
            if (known[i]) {
                uint32_t b; memcpy(&b, x + i, 4);
                if (b >> 31) b = 0;
                if ((int)(b >> SH) == bin) v[c++] = b;
            }
        /* selection by counting the low 16 bits */
        long *h2 = (long *)calloc(1 << 16, sizeof(long));
        if (!h2) { free(v); free(hist); return -1; }
        for (long i = 0; i < m; i++) h2[v[i] & 0xffff]++;
        long a2 = 0; int low = 0;
        while (a2 + h2[low] <= r) a2 += h2[low++];
        uint32_t bits = ((uint32_t)bin << SH) | (uint32_t)low;
        memcpy(&res[w], &bits, 4);
        free(h2); free(v);
    }
    free(hist);
    *lo = res[0]; *hi = res[1];
    return cnt;
}
