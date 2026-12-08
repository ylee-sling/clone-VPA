/* SPDX-License-Identifier: GPL-3.0-only */
/* Copyright (C) 2026 SLING AI Inc. */
/*
 * Native kernels of CBF-DeGG-Flow Stage A (Section 4.6.4, Algorithm 2).
 *
 * Batched weighted projection onto a polyhedron whose rows share one sparsity
 * pattern (CSR):
 *
 *     minimize (x - y)^T W (x - y)   subject to   G x <= h,        W = diag(1 / w_inv) > 0.
 *
 * For Stage A the chunk has 3H = 96 translational variables and every row of
 * P_t touches at most two consecutive knots (<= 6 nonzeros, Section 6), so
 *
 *   - a Hildreth sweep costs O(nnz) instead of a dense O(m n) product, and
 *   - the reduced KKT matrix  I + A^T D A  of an interior-point step is banded
 *     with half-bandwidth 5, so its Cholesky factorization costs O(n).
 *
 * Two operations, selected per call:
 *
 *   1. HILDRETH (Algorithm 2, lines 11-17): `max_sweeps` Gauss-Seidel sweeps of
 *      Hildreth's dual coordinate ascent in the row order `order`, warm-started
 *      from `lam`, with the same stopping test as
 *      cma_vpa.safety.qp_solvers.hildreth (iterates agree to rounding).
 *
 *   2. EXACT projection with a KKT certificate (used for the last Euler step,
 *      Lemma 17(c)): a Mehrotra predictor-corrector interior-point iteration on
 *      the row- and variable-scaled problem
 *
 *          minimize 1/2 ||u||^2   subject to   A u <= b,   ||A_r|| = 1,
 *          u = W^{1/2} (x - y) / delta,  delta = largest violation of y,
 *
 *      identifies the active set, which is then polished by the primal-dual
 *      active-set iteration (the equality-constrained projection on the working
 *      set, solved by a dense Cholesky factorization that skips dependent rows,
 *      with iterative refinement). A point is returned as EXACT only if it
 *      satisfies the KKT conditions: stationarity by construction
 *      (x = y - W^-1 G^T lam), lam >= 0, and G x <= h on every live row within
 *
 *          feas_tol (1 + |h_r|)  +  4 eps (|G_r| W^-1 |G|^T lam + |h_r - G_r y|),
 *
 *      the tolerance of the PyTorch solver plus the rounding error of
 *      evaluating row r at x = y - W^-1 G^T lam (which dominates only when the
 *      multipliers are large). The multipliers of the interior-point iterate
 *      are tested as a Farkas ray in every iteration: if they prove that no
 *      feasible point exists within the box implied by the single-variable
 *      rows (the chunk box of Stage A), or within 1e6 violation distances when
 *      the rows imply no box, the problem is reported INFEASIBLE. Anything that
 *      is neither certified optimal nor certified infeasible is reported
 *      without the EXACT bit and the caller falls back to the PyTorch solver.
 *
 * No dynamic memory is touched inside the per-element loops; one workspace is
 * allocated per call. Plain C99, no external dependencies.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 199309L
#endif

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CMA_QP_ABI 3

#define ST_FEASIBLE 1    /* x satisfies every live row within feas_tol (1 + |h|) */
#define ST_EXACT 2       /* x carries a KKT certificate */
#define ST_CONVERGED 4   /* Hildreth stopped by its convergence test */
#define ST_UNCERTIFIED 8 /* exact projection requested but not certified */
#define ST_INFEASIBLE 16 /* Farkas ray found: the polyhedron is empty */

#define IPM_TRY_STABLE 1e-3  /* complementarity below which a working set that stopped changing is polished */
#define IPM_TRY_MU 1e-6      /* ... and below which it is polished regardless (then every three decades) */
#define IPM_TOL_MU 1e-11     /* interior-point convergence (scaled units, largest violation = 1) */
#define IPM_TOL_RP 1e-10
#define POLISH_EARLY 6       /* active-set iterations of a polish before / at convergence */
#define POLISH_FINAL 16
#define POLISH_SINGLE 48      /* one-row-at-a-time rescue of a degenerate working set */
#define REFINE_STEPS 2
#define PIVOT_TOL 1e-9       /* squared pivot below which a working-set row is dependent */
#define FARKAS_RADIUS 1e6    /* no box: no feasible point within this many violation distances */
#define ROUND_ALLOW 4.0      /* multiples of eps |.| allowed in the feasibility test */
#define DBL_EPS 2.220446049250313e-16

static double now_seconds(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

int cma_qp_abi_version(void) { return CMA_QP_ABI; }

typedef struct {
    int m, n, nnz, bw, kmax;
    const int32_t *indptr, *indices;
    int32_t *cmin, *cmax;      /* (m) column range of every row */
    /* per element, original units */
    unsigned char *live;       /* (m) */
    double *qinv, *hs;         /* (m) */
    /* scaled problem */
    int ma;
    int32_t *rows;             /* (m) live row ids */
    double *d;                 /* (m) row scale 1 / sqrt(q_r) */
    double *a;                 /* (nnz) scaled coefficients */
    double *b;                 /* (m) scaled right-hand side */
    double *thr;               /* (m) feasibility threshold in scaled units */
    double *thr_eff;           /* (m) threshold + rounding allowance of the last polish */
    double *lo, *hi;           /* (n) box implied by the single-variable rows */
    unsigned char *guess, *tried; /* (m) working-set guess of the interior-point iterate / last polished */
    double *sw;                /* (n) sqrt(w_inv) */
    double *s, *z, *ds, *dz, *rp, *t1, *t2, *res, *mu_full; /* (m) */
    double *u, *du, *rd, *rhs; /* (n) */
    double *H;                 /* (n * n) banded Cholesky factor (lower) */
    /* polish */
    unsigned char *inA, *inB;  /* (m) */
    int32_t *act;              /* (kmax) working set, sorted by first column */
    int32_t *first;            /* (kmax) envelope: first working-set row that can overlap row i */
    int32_t *bucket;           /* (n + 1) counting-sort scratch */
    unsigned char *skip;       /* (kmax) */
    double *Q, *L;             /* (kmax * kmax) */
    double *mu, *cv, *rr;      /* (kmax) */
} ws_t;

static void ws_free(ws_t *w)
{
    free(w->cmin); free(w->cmax); free(w->live); free(w->qinv); free(w->hs); free(w->rows);
    free(w->d); free(w->a); free(w->b); free(w->thr); free(w->thr_eff); free(w->lo); free(w->hi);
    free(w->guess); free(w->tried); free(w->sw); free(w->s); free(w->z);
    free(w->ds); free(w->dz); free(w->rp); free(w->t1); free(w->t2); free(w->res);
    free(w->mu_full); free(w->u); free(w->du); free(w->rd); free(w->rhs); free(w->H);
    free(w->inA); free(w->inB); free(w->act); free(w->first); free(w->bucket); free(w->skip);
    free(w->Q); free(w->L);
    free(w->mu); free(w->cv); free(w->rr);
}

static int ws_alloc(ws_t *w, int m, int n, int nnz, int exact)
{
    size_t M = (size_t)(m > 0 ? m : 1), N = (size_t)(n > 0 ? n : 1), Z = (size_t)(nnz > 0 ? nnz : 1);
    size_t K;
    memset(w, 0, sizeof(*w));
    w->m = m; w->n = n; w->nnz = nnz;
    w->kmax = m < 2 * n ? m : 2 * n;
    if (w->kmax < 1) w->kmax = 1;
    K = (size_t)w->kmax;
    w->cmin = (int32_t *)malloc(M * sizeof(int32_t));
    w->cmax = (int32_t *)malloc(M * sizeof(int32_t));
    w->live = (unsigned char *)malloc(M);
    w->qinv = (double *)malloc(M * sizeof(double));
    w->hs = (double *)malloc(M * sizeof(double));
    if (!w->cmin || !w->cmax || !w->live || !w->qinv || !w->hs) return -1;
    if (!exact) return 0;
    w->rows = (int32_t *)malloc(M * sizeof(int32_t));
    w->d = (double *)malloc(M * sizeof(double));
    w->a = (double *)malloc(Z * sizeof(double));
    w->b = (double *)malloc(M * sizeof(double));
    w->thr = (double *)malloc(M * sizeof(double));
    w->thr_eff = (double *)malloc(M * sizeof(double));
    w->lo = (double *)malloc(N * sizeof(double));
    w->hi = (double *)malloc(N * sizeof(double));
    w->guess = (unsigned char *)malloc(M);
    w->tried = (unsigned char *)malloc(M);
    w->sw = (double *)malloc(N * sizeof(double));
    w->s = (double *)malloc(M * sizeof(double));
    w->z = (double *)malloc(M * sizeof(double));
    w->ds = (double *)malloc(M * sizeof(double));
    w->dz = (double *)malloc(M * sizeof(double));
    w->rp = (double *)malloc(M * sizeof(double));
    w->t1 = (double *)malloc(M * sizeof(double));
    w->t2 = (double *)malloc(M * sizeof(double));
    w->res = (double *)malloc(M * sizeof(double));
    w->mu_full = (double *)malloc(M * sizeof(double));
    w->u = (double *)malloc(N * sizeof(double));
    w->du = (double *)malloc(N * sizeof(double));
    w->rd = (double *)malloc(N * sizeof(double));
    w->rhs = (double *)malloc(N * sizeof(double));
    w->H = (double *)malloc(N * N * sizeof(double));
    w->inA = (unsigned char *)malloc(M);
    w->inB = (unsigned char *)malloc(M);
    w->act = (int32_t *)malloc(K * sizeof(int32_t));
    w->first = (int32_t *)malloc(K * sizeof(int32_t));
    w->bucket = (int32_t *)malloc((N + 1) * sizeof(int32_t));
    w->skip = (unsigned char *)malloc(K);
    w->Q = (double *)malloc(K * K * sizeof(double));
    w->L = (double *)malloc(K * K * sizeof(double));
    w->mu = (double *)malloc(K * sizeof(double));
    w->cv = (double *)malloc(K * sizeof(double));
    w->rr = (double *)malloc(K * sizeof(double));
    if (!w->rows || !w->d || !w->a || !w->b || !w->thr || !w->thr_eff || !w->lo || !w->hi || !w->guess ||
        !w->tried || !w->sw || !w->s || !w->z || !w->ds ||
        !w->dz || !w->rp || !w->t1 || !w->t2 || !w->res || !w->mu_full || !w->u || !w->du ||
        !w->rd || !w->rhs || !w->H || !w->inA || !w->inB || !w->act || !w->first || !w->bucket ||
        !w->skip || !w->Q ||
        !w->L || !w->mu || !w->cv || !w->rr)
        return -1;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* sparse helpers on the scaled rows                                         */
/* ------------------------------------------------------------------------- */
static inline double row_dot(const ws_t *w, const double *val, int r, const double *x)
{
    double acc = 0.0;
    for (int p = w->indptr[r]; p < w->indptr[r + 1]; ++p) acc += val[p] * x[w->indices[p]];
    return acc;
}

/* out = A^T v over the live rows */
static void at_mul(const ws_t *w, const double *v, double *out)
{
    memset(out, 0, (size_t)w->n * sizeof(double));
    for (int i = 0; i < w->ma; ++i) {
        int r = w->rows[i];
        double vr = v[r];
        if (vr == 0.0) continue;
        for (int p = w->indptr[r]; p < w->indptr[r + 1]; ++p) out[w->indices[p]] += vr * w->a[p];
    }
}

/* a_r . a_q for two scaled rows (columns sorted ascending within a row) */
static double rows_dot(const ws_t *w, int r, int q)
{
    int p, e, p2, e2;
    double acc = 0.0;
    if (w->cmax[r] < w->cmin[q] || w->cmax[q] < w->cmin[r]) return 0.0;
    p = w->indptr[r]; e = w->indptr[r + 1];
    p2 = w->indptr[q]; e2 = w->indptr[q + 1];
    while (p < e && p2 < e2) {
        int c = w->indices[p], c2 = w->indices[p2];
        if (c == c2) { acc += w->a[p] * w->a[p2]; ++p; ++p2; }
        else if (c < c2) ++p;
        else ++p2;
    }
    return acc;
}

/* ------------------------------------------------------------------------- */
/* banded Cholesky of H = I + A^T diag(dd) A  (lower triangle, half-bandwidth bw) */
/* ------------------------------------------------------------------------- */
static int factor_normal(ws_t *w, const double *dd)
{
    int n = w->n, bw = w->bw;
    double *H = w->H;
    for (int i = 0; i < n; ++i) {
        int j0 = i - bw < 0 ? 0 : i - bw;
        for (int j = j0; j < i; ++j) H[(size_t)i * n + j] = 0.0;
        H[(size_t)i * n + i] = 1.0;
    }
    for (int k = 0; k < w->ma; ++k) {
        int r = w->rows[k];
        double dr = dd[r];
        int p0 = w->indptr[r], p1 = w->indptr[r + 1];
        for (int p = p0; p < p1; ++p) {
            double v = dr * w->a[p];
            size_t base = (size_t)w->indices[p] * n;
            for (int q = p0; q <= p; ++q) H[base + w->indices[q]] += v * w->a[q];
        }
    }
    for (int j = 0; j < n; ++j) {
        int k0 = j - bw < 0 ? 0 : j - bw;
        int i1 = j + bw >= n ? n - 1 : j + bw;
        double sum = H[(size_t)j * n + j], l;
        for (int k = k0; k < j; ++k) sum -= H[(size_t)j * n + k] * H[(size_t)j * n + k];
        if (!(sum > 0.0) || !isfinite(sum)) return -1;
        l = sqrt(sum);
        H[(size_t)j * n + j] = l;
        for (int i = j + 1; i <= i1; ++i) {
            int kk = i - bw < k0 ? k0 : i - bw;
            double t = H[(size_t)i * n + j];
            for (int k = kk; k < j; ++k) t -= H[(size_t)i * n + k] * H[(size_t)j * n + k];
            H[(size_t)i * n + j] = t / l;
        }
    }
    return 0;
}

static void solve_normal(const ws_t *w, double *v)
{
    int n = w->n, bw = w->bw;
    const double *H = w->H;
    for (int i = 0; i < n; ++i) {
        int k0 = i - bw < 0 ? 0 : i - bw;
        double t = v[i];
        for (int k = k0; k < i; ++k) t -= H[(size_t)i * n + k] * v[k];
        v[i] = t / H[(size_t)i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        int k1 = i + bw >= n ? n - 1 : i + bw;
        double t = v[i];
        for (int k = i + 1; k <= k1; ++k) t -= H[(size_t)k * n + i] * v[k];
        v[i] = t / H[(size_t)i * n + i];
    }
}

/* ------------------------------------------------------------------------- */
/* working-set solve: (A_S A_S^T) mu = -b_S, dependent rows skipped (mu = 0)  */
/*                                                                           */
/* The working set is sorted by first column, so A_S A_S^T has a skyline     */
/* profile: row i can only overlap rows first[i] .. i. Cholesky fill stays   */
/* inside the profile, which makes the factorization O(k b^2) for Stage A    */
/* (b = active rows on three consecutive knots) and plain dense Cholesky for */
/* unstructured rows (first[i] = 0).                                         */
/* ------------------------------------------------------------------------- */
static void chol_skip(ws_t *w, int k)
{
    int K = w->kmax;
    double *L = w->L;
    const double *Q = w->Q;
    const int32_t *first = w->first;
    for (int i = 0; i < k; ++i) {
        int fi = first[i];
        double sum;
        for (int j = fi; j < i; ++j) {
            double t;
            int c0;
            if (w->skip[j]) { L[(size_t)i * K + j] = 0.0; continue; }
            t = Q[(size_t)i * K + j];
            c0 = first[j] > fi ? first[j] : fi;
            for (int c = c0; c < j; ++c) t -= L[(size_t)i * K + c] * L[(size_t)j * K + c];
            L[(size_t)i * K + j] = t / L[(size_t)j * K + j];
        }
        sum = Q[(size_t)i * K + i];
        for (int c = fi; c < i; ++c) sum -= L[(size_t)i * K + c] * L[(size_t)i * K + c];
        if (!(sum > PIVOT_TOL)) {
            w->skip[i] = 1;
            for (int c = fi; c < i; ++c) L[(size_t)i * K + c] = 0.0;
            L[(size_t)i * K + i] = 1.0;
        } else {
            w->skip[i] = 0;
            L[(size_t)i * K + i] = sqrt(sum);
        }
    }
}

static void chol_skip_solve(const ws_t *w, int k, double *v)
{
    int K = w->kmax;
    const double *L = w->L;
    const int32_t *first = w->first;
    for (int i = 0; i < k; ++i) {
        double t;
        if (w->skip[i]) { v[i] = 0.0; continue; }
        t = v[i];
        for (int c = first[i]; c < i; ++c) t -= L[(size_t)i * K + c] * v[c];
        v[i] = t / L[(size_t)i * K + i];
    }
    for (int i = k - 1; i >= 0; --i) {
        double t;
        if (w->skip[i]) { v[i] = 0.0; continue; }
        t = v[i];
        for (int c = i + 1; c < k && first[c] <= i; ++c) t -= L[(size_t)c * K + i] * v[c];
        v[i] = t / L[(size_t)i * K + i];
    }
}

/*
 * Primal-dual active-set polish from the working set marked in w->inA.
 * On success w->mu_full holds the scaled multipliers (>= 0, zero off the set)
 * and 1 is returned; otherwise 0.
 */
static int polish(ws_t *w, int max_it, int single)
{
    int K = w->kmax, n = w->n;
    for (int it = 0; it < max_it; ++it) {
        int k = 0, ok = 1, changed = 0;
        /* working set sorted by first column (counting sort) */
        memset(w->bucket, 0, (size_t)(n + 1) * sizeof(int32_t));
        for (int i = 0; i < w->ma; ++i) {
            int r = w->rows[i];
            if (w->inA[r]) { ++w->bucket[w->cmin[r] + 1]; ++k; }
        }
        if (k > K) return 0;
        for (int c = 0; c < n; ++c) w->bucket[c + 1] += w->bucket[c];
        for (int i = 0; i < w->ma; ++i) {
            int r = w->rows[i];
            if (w->inA[r]) w->act[w->bucket[w->cmin[r]]++] = r;
        }
        for (int i = 0, f = 0; i < k; ++i) {
            int lo = w->cmin[w->act[i]] - w->bw;
            while (w->cmin[w->act[f]] < lo) ++f;
            w->first[i] = f;
        }
        for (int i = 0; i < k; ++i) {
            int r = w->act[i];
            for (int j = w->first[i]; j < i; ++j) w->Q[(size_t)i * K + j] = rows_dot(w, r, w->act[j]);
            w->Q[(size_t)i * K + i] = 1.0;       /* rows are scaled to unit norm */
            w->cv[i] = -w->b[r];
            w->mu[i] = w->cv[i];
        }
        chol_skip(w, k);
        chol_skip_solve(w, k, w->mu);
        /* iterative refinement on the kept rows */
        for (int step = 0; step < REFINE_STEPS; ++step) {
            for (int i = 0; i < k; ++i) {
                double t;
                if (w->skip[i]) { w->rr[i] = 0.0; continue; }
                t = w->cv[i];
                for (int j = w->first[i]; j <= i; ++j) if (!w->skip[j]) t -= w->Q[(size_t)i * K + j] * w->mu[j];
                for (int j = i + 1; j < k && w->first[j] <= i; ++j)
                    if (!w->skip[j]) t -= w->Q[(size_t)j * K + i] * w->mu[j];
                w->rr[i] = t;
            }
            chol_skip_solve(w, k, w->rr);
            for (int i = 0; i < k; ++i) if (!w->skip[i]) w->mu[i] += w->rr[i];
        }

        for (int i = 0; i < w->ma; ++i) w->mu_full[w->rows[i]] = 0.0;
        for (int i = 0; i < k; ++i) {
            if (!w->skip[i]) {
                w->mu_full[w->act[i]] = w->mu[i];
                if (!(w->mu[i] >= 0.0)) ok = 0;
            }
        }
        /* u = -A^T mu (scratch w->rhs: the interior-point iterate w->u is kept) and |A|^T |mu| (w->du) */
        memset(w->rhs, 0, (size_t)n * sizeof(double));
        memset(w->du, 0, (size_t)n * sizeof(double));
        for (int i = 0; i < k; ++i) {
            int r = w->act[i];
            double v = w->skip[i] ? 0.0 : w->mu[i];
            if (v == 0.0) continue;
            for (int p = w->indptr[r]; p < w->indptr[r + 1]; ++p) {
                w->rhs[w->indices[p]] -= v * w->a[p];
                w->du[w->indices[p]] += fabs(v * w->a[p]);
            }
        }
        for (int i = 0; i < w->ma; ++i) {
            int r = w->rows[i];
            double res = -w->b[r], mag = fabs(w->b[r]);
            for (int p = w->indptr[r]; p < w->indptr[r + 1]; ++p) {
                res += w->a[p] * w->rhs[w->indices[p]];
                mag += fabs(w->a[p]) * w->du[w->indices[p]];
            }
            w->res[r] = res;
            w->thr_eff[r] = w->thr[r] + ROUND_ALLOW * DBL_EPS * mag;
            if (!(res <= w->thr_eff[r])) ok = 0;
        }
        if (ok) return 1;
        if (single) {
            /* one change per iteration: drop the most negative multiplier, else add the most violated row */
            int pick = -1;
            double worst = 0.0;
            for (int i = 0; i < k; ++i)
                if (!w->skip[i] && w->mu[i] < worst) { worst = w->mu[i]; pick = w->act[i]; }
            if (pick >= 0) { w->inA[pick] = 0; continue; }
            for (int i = 0; i < w->ma; ++i) {
                int r = w->rows[i];
                double excess = w->res[r] - w->thr_eff[r];
                if (!w->inA[r] && excess > worst) { worst = excess; pick = r; }
            }
            if (pick < 0) return 0;              /* only dependent rows of the set are violated */
            w->inA[pick] = 1;
            continue;
        }
        for (int i = 0; i < w->ma; ++i) {
            int r = w->rows[i];
            unsigned char in = (w->mu_full[r] + w->res[r]) > 0.0;
            if (in != w->inA[r]) changed = 1;
            w->inB[r] = in;
        }
        if (!changed) return 0;
        for (int i = 0; i < w->ma; ++i) { int r = w->rows[i]; w->inA[r] = w->inB[r]; }
    }
    return 0;
}

/*
 * Exact projection of one element. Returns ST_EXACT (lam and x written; tol_row
 * holds the per-row feasibility tolerance of the certificate in original units),
 * ST_INFEASIBLE or ST_UNCERTIFIED (lam and x untouched).
 */
static int exact_project(ws_t *w, const double *G, const double *h, const double *winv,
                         const double *y, double feas_tol, int max_iter, double *lam, double *x,
                         double *tol_row, int32_t *iters)
{
    int m = w->m, n = w->n, ma = 0, stable = 0, have_guess = 0, boxed = 1;
    double delta = 0.0, radius, try_at = IPM_TRY_MU;
    *iters = 0;
    for (int j = 0; j < n; ++j) {
        w->sw[j] = winv ? sqrt(winv[j]) : 1.0;
        w->lo[j] = -INFINITY; w->hi[j] = INFINITY;
    }
    for (int r = 0; r < m; ++r) {
        double dr, by, gv = 0.0;
        int nz = 0, col = -1;
        if (!w->live[r]) { w->d[r] = 0.0; continue; }
        w->rows[ma++] = r;
        dr = sqrt(w->qinv[r]);
        w->d[r] = dr;
        by = 0.0;
        for (int p = w->indptr[r]; p < w->indptr[r + 1]; ++p) {
            int c = w->indices[p];
            w->a[p] = dr * G[p] * w->sw[c];
            by += G[p] * y[c];
            if (G[p] != 0.0) { ++nz; col = c; gv = G[p]; }
        }
        w->b[r] = dr * (h[r] - by);
        if (-w->b[r] > delta) delta = -w->b[r];
        if (nz == 1) {                           /* single-variable row: a bound on x[col] */
            double bound = h[r] / gv;
            if (gv > 0.0) { if (bound < w->hi[col]) w->hi[col] = bound; }
            else { if (bound > w->lo[col]) w->lo[col] = bound; }
        }
    }
    w->ma = ma;
    if (!isfinite(delta)) return ST_UNCERTIFIED;
    if (ma == 0 || delta <= 0.0) {             /* y is feasible: the projection is y itself */
        for (int r = 0; r < m; ++r) { lam[r] = 0.0; tol_row[r] = feas_tol * (1.0 + fabs(h[r])); }
        memcpy(x, y, (size_t)n * sizeof(double));
        return ST_EXACT;
    }
    /* radius (scaled units) of a ball around y that contains every feasible point */
    radius = 0.0;
    for (int j = 0; j < n; ++j) {
        double a1, a2, far;
        if (!isfinite(w->lo[j]) || !isfinite(w->hi[j])) { boxed = 0; break; }
        if (w->lo[j] > w->hi[j] + feas_tol * (1.0 + fabs(w->lo[j]) + fabs(w->hi[j]))) return ST_INFEASIBLE;
        a1 = fabs(y[j] - w->lo[j]); a2 = fabs(w->hi[j] - y[j]);
        far = (a1 > a2 ? a1 : a2) / w->sw[j];
        radius += far * far;
    }
    radius = boxed ? sqrt(radius) / delta : FARKAS_RADIUS;
    for (int i = 0; i < ma; ++i) {
        int r = w->rows[i];
        w->b[r] /= delta;
        w->thr[r] = feas_tol * (1.0 + fabs(h[r])) * w->d[r] / delta;
        w->tried[r] = 2;                         /* matches no guess */
    }

    /* ---- Mehrotra predictor-corrector on  min 1/2 ||u||^2  s.t.  A u + s = b,  s >= 0 ---- */
    memset(w->u, 0, (size_t)n * sizeof(double));
    for (int i = 0; i < ma; ++i) {
        int r = w->rows[i];
        w->s[r] = w->b[r] > 1.0 ? w->b[r] : 1.0;
        w->z[r] = 1.0;
    }
    for (int it = 0; it < max_iter; ++it) {
        double mu = 0.0, rpn = 0.0, rdn = 0.0, zmax = 0.0, bz = 0.0, atz = 0.0, alpha, mu_aff, sigma;
        int converged, same = have_guess, untried = 0;
        at_mul(w, w->z, w->rd);
        for (int j = 0; j < n; ++j) {
            atz += w->rd[j] * w->rd[j];
            w->rd[j] += w->u[j];
            if (fabs(w->rd[j]) > rdn) rdn = fabs(w->rd[j]);
        }
        for (int i = 0; i < ma; ++i) {
            int r = w->rows[i];
            unsigned char in = w->z[r] > w->s[r];
            w->rp[r] = row_dot(w, w->a, r, w->u) + w->s[r] - w->b[r];
            if (fabs(w->rp[r]) > rpn) rpn = fabs(w->rp[r]);
            mu += w->s[r] * w->z[r];
            bz += w->b[r] * w->z[r];
            if (w->z[r] > zmax) zmax = w->z[r];
            if (!have_guess || in != w->guess[r]) same = 0;
            if (in != w->tried[r]) untried = 1;
            w->guess[r] = in;
        }
        have_guess = 1;
        stable = same ? stable + 1 : 0;
        mu /= ma;
        *iters = it;
        if (!isfinite(mu) || !isfinite(rpn) || !isfinite(rdn)) return ST_UNCERTIFIED;
        /* Farkas ray: z >= 0 and A u <= b imply b.z >= (A^T z).u >= -||A^T z|| ||u||; every feasible u has ||u|| <= radius */
        if (bz < 0.0 && -bz > 2.0 * radius * sqrt(atz)) return ST_INFEASIBLE;
        /* the dual residual is not part of the test: the polish restores stationarity exactly */
        converged = mu <= IPM_TOL_MU && rpn <= IPM_TOL_RP;
        if (converged || (untried && ((stable >= 2 && mu <= IPM_TRY_STABLE) || mu <= try_at))) {
            for (int i = 0; i < ma; ++i) { int r = w->rows[i]; w->inA[r] = w->guess[r]; w->tried[r] = w->guess[r]; }
            if (mu <= try_at) try_at *= 1e-3;
            if (polish(w, converged ? POLISH_FINAL : POLISH_EARLY, 0)) goto certified;
            if (converged) {
                /* degenerate working set: retry from the same guess, one row at a time */
                for (int i = 0; i < ma; ++i) { int r = w->rows[i]; w->inA[r] = w->guess[r]; }
                if (polish(w, POLISH_SINGLE, 1)) goto certified;
                return ST_UNCERTIFIED;
            }
        }
        if (zmax > 1e15) break;

        for (int i = 0; i < ma; ++i) { int r = w->rows[i]; w->t1[r] = w->z[r] / w->s[r]; }
        if (factor_normal(w, w->t1) != 0) break;
        /* predictor: r_c = s z */
        for (int i = 0; i < ma; ++i) {
            int r = w->rows[i];
            w->t2[r] = w->t1[r] * w->rp[r] - w->z[r];
        }
        at_mul(w, w->t2, w->rhs);
        for (int j = 0; j < n; ++j) w->du[j] = -(w->rd[j] + w->rhs[j]);
        solve_normal(w, w->du);
        alpha = 1.0;
        for (int i = 0; i < ma; ++i) {
            int r = w->rows[i];
            double dsr = -w->rp[r] - row_dot(w, w->a, r, w->du);
            double dzr = -w->z[r] - w->t1[r] * dsr;
            w->ds[r] = dsr; w->dz[r] = dzr;
            if (dsr < 0.0 && -w->s[r] / dsr < alpha) alpha = -w->s[r] / dsr;
            if (dzr < 0.0 && -w->z[r] / dzr < alpha) alpha = -w->z[r] / dzr;
        }
        mu_aff = 0.0;
        for (int i = 0; i < ma; ++i) {
            int r = w->rows[i];
            mu_aff += (w->s[r] + alpha * w->ds[r]) * (w->z[r] + alpha * w->dz[r]);
        }
        mu_aff /= ma;
        sigma = mu_aff / mu;
        sigma = sigma * sigma * sigma;
        if (sigma > 1.0) sigma = 1.0;
        /* corrector: r_c = s z + ds_aff dz_aff - sigma mu */
        for (int i = 0; i < ma; ++i) {
            int r = w->rows[i];
            double rc = w->s[r] * w->z[r] + w->ds[r] * w->dz[r] - sigma * mu;
            w->res[r] = rc;                                   /* keep r_c for dz */
            w->t2[r] = (w->z[r] * w->rp[r] - rc) / w->s[r];
        }
        at_mul(w, w->t2, w->rhs);
        for (int j = 0; j < n; ++j) w->du[j] = -(w->rd[j] + w->rhs[j]);
        solve_normal(w, w->du);
        {
            double amax = 1e300;
            for (int i = 0; i < ma; ++i) {
                int r = w->rows[i];
                double dsr = -w->rp[r] - row_dot(w, w->a, r, w->du);
                double dzr = (-w->res[r] - w->z[r] * dsr) / w->s[r];
                w->ds[r] = dsr; w->dz[r] = dzr;
                if (dsr < 0.0 && -w->s[r] / dsr < amax) amax = -w->s[r] / dsr;
                if (dzr < 0.0 && -w->z[r] / dzr < amax) amax = -w->z[r] / dzr;
            }
            alpha = 0.995 * amax;
            if (alpha > 1.0) alpha = 1.0;
        }
        if (!(alpha > 1e-13)) break;
        for (int j = 0; j < n; ++j) w->u[j] += alpha * w->du[j];
        for (int i = 0; i < ma; ++i) {
            int r = w->rows[i];
            w->s[r] += alpha * w->ds[r];
            w->z[r] += alpha * w->dz[r];
        }
    }
    /* iteration cap or numerical breakdown: polish the last working set */
    for (int i = 0; i < ma; ++i) { int r = w->rows[i]; w->inA[r] = w->z[r] > w->s[r]; }
    if (!polish(w, POLISH_FINAL, 0)) {
        for (int i = 0; i < ma; ++i) { int r = w->rows[i]; w->inA[r] = w->z[r] > w->s[r]; }
        if (!polish(w, POLISH_SINGLE, 1)) return ST_UNCERTIFIED;
    }

certified:
    for (int r = 0; r < m; ++r) {
        double v = w->live[r] ? delta * w->d[r] * w->mu_full[r] : 0.0;
        lam[r] = v > 0.0 ? v : 0.0;
        tol_row[r] = w->live[r] ? w->thr_eff[r] * delta / w->d[r] : 0.0;
    }
    memcpy(x, y, (size_t)n * sizeof(double));
    for (int r = 0; r < m; ++r) {
        double lr = lam[r];
        if (lr == 0.0) continue;
        for (int p = w->indptr[r]; p < w->indptr[r + 1]; ++p) {
            int c = w->indices[p];
            x[c] -= lr * (winv ? winv[c] : 1.0) * G[p];
        }
    }
    return ST_EXACT;
}

/*
 * Batched entry point (see the file header). All arrays are C-contiguous.
 *
 *   indptr (m + 1), indices (nnz)   shared CSR pattern, columns ascending within a row
 *   values (B, nnz), h (B, m), mask (B, m) or NULL, winv (B, n) or NULL, y (B, n)
 *   order (m) or NULL               Hildreth row order
 *   lam (B, m)                      in: warm start, out: multipliers
 *   x (B, n), status (B), sweeps (B), iters (B), max_violation (B), seconds (B)   outputs
 *
 * Returns 0, or -1 if the workspace could not be allocated, -2 on bad arguments.
 */
int cma_project_batch(int B, int m, int n, const int32_t *indptr, const int32_t *indices,
                      const double *values, const double *h, const unsigned char *mask,
                      const double *winv, const double *y, const int32_t *order, int max_sweeps,
                      int exact, double tol, double feas_tol, int max_ipm_iter, double *lam,
                      double *x, int32_t *status, int32_t *sweeps, int32_t *iters,
                      double *max_violation, double *seconds)
{
    ws_t w;
    int nnz;
    if (B < 0 || m < 0 || n <= 0 || !indptr || !values || !h || !y || !lam || !x || !status) return -2;
    nnz = indptr[m];
    if (ws_alloc(&w, m, n, nnz, exact) != 0) { ws_free(&w); return -1; }
    w.indptr = indptr; w.indices = indices;
    w.bw = 0;
    for (int r = 0; r < m; ++r) {
        int lo = n, hi = -1;
        for (int p = indptr[r]; p < indptr[r + 1]; ++p) {
            int c = indices[p];
            if (c < 0 || c >= n) { ws_free(&w); return -2; }
            if (c < lo) lo = c;
            if (c > hi) hi = c;
        }
        w.cmin[r] = lo; w.cmax[r] = hi;
        if (hi >= lo && hi - lo > w.bw) w.bw = hi - lo;
    }

    for (int e = 0; e < B; ++e) {
        const double *G = values + (size_t)e * nnz;
        const double *he = h + (size_t)e * m;
        const unsigned char *me = mask ? mask + (size_t)e * m : NULL;
        const double *we = winv ? winv + (size_t)e * n : NULL;
        const double *ye = y + (size_t)e * n;
        double *le = lam + (size_t)e * m;
        double *xe = x + (size_t)e * n;
        double t0 = now_seconds(), vmax = 0.0;
        int st = 0, ns = 0, conv = 0, feasible = 1;
        int32_t ni = 0;

        for (int r = 0; r < m; ++r) {
            double q = 0.0;
            for (int p = indptr[r]; p < indptr[r + 1]; ++p)
                q += (we ? we[indices[p]] : 1.0) * G[p] * G[p];
            w.live[r] = (unsigned char)((me ? me[r] != 0 : 1) && q > 0.0 && isfinite(q));
            w.qinv[r] = w.live[r] ? 1.0 / q : 0.0;
            w.hs[r] = w.live[r] ? he[r] : 0.0;
            le[r] = (w.live[r] && le[r] > 0.0) ? le[r] : 0.0;   /* clip the warm start; NaN -> 0 */
        }
        memcpy(xe, ye, (size_t)n * sizeof(double));
        for (int r = 0; r < m; ++r) {
            double lr = le[r];
            if (lr == 0.0) continue;
            for (int p = indptr[r]; p < indptr[r + 1]; ++p)
                xe[indices[p]] -= lr * (we ? we[indices[p]] : 1.0) * G[p];
        }

        /* ---- Hildreth sweeps (Algorithm 2, lines 11-17) ---- */
        while (ns < max_sweeps && !conv) {
            double maxdl = 0.0, lmax = 0.0;
            int feas = 1;
            for (int i = 0; i < m; ++i) {
                int r = order ? order[i] : i;
                double viol, nl, dl;
                if (!w.live[r]) continue;
                viol = row_dot(&w, G, r, xe) - w.hs[r];
                nl = le[r] + viol * w.qinv[r];
                if (nl < 0.0) nl = 0.0;
                dl = nl - le[r];
                if (dl != 0.0) {
                    for (int p = indptr[r]; p < indptr[r + 1]; ++p)
                        xe[indices[p]] -= dl * (we ? we[indices[p]] : 1.0) * G[p];
                    le[r] = nl;
                    if (fabs(dl) > maxdl) maxdl = fabs(dl);
                }
            }
            ++ns;
            for (int r = 0; r < m; ++r) {
                double v;
                if (!w.live[r]) continue;
                if (le[r] > lmax) lmax = le[r];
                v = row_dot(&w, G, r, xe) - w.hs[r];
                if (v > feas_tol * (1.0 + fabs(w.hs[r]))) feas = 0;
            }
            conv = feas && maxdl <= tol * (1.0 + lmax);
        }
        if (conv) st |= ST_CONVERGED;

        if (exact) {
            /* w.t1 receives the per-row tolerance of the certificate (original units) */
            int r = exact_project(&w, G, he, we, ye, feas_tol, max_ipm_iter, le, xe, w.t1, &ni);
            st |= r;
        }

        for (int r = 0; r < m; ++r) {
            double v, tol_r;
            if (!w.live[r]) continue;
            v = row_dot(&w, G, r, xe) - w.hs[r];
            if (v > vmax) vmax = v;
            tol_r = feas_tol * (1.0 + fabs(w.hs[r]));
            if ((st & ST_EXACT) && 2.0 * w.t1[r] > tol_r) tol_r = 2.0 * w.t1[r];
            if (!(v <= tol_r)) feasible = 0;
        }
        if (feasible) st |= ST_FEASIBLE;
        else if (st & ST_EXACT) st = (st & ~ST_EXACT) | ST_UNCERTIFIED;   /* rounding: do not certify */
        status[e] = st;
        if (sweeps) sweeps[e] = ns;
        if (iters) iters[e] = ni;
        if (max_violation) max_violation[e] = vmax;
        if (seconds) seconds[e] = now_seconds() - t0;
    }
    ws_free(&w);
    return 0;
}
