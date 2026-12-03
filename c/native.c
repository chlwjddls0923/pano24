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
