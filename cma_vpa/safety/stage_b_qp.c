/* SPDX-License-Identifier: GPL-3.0-only */
/* Copyright (C) 2026 SLING AI Inc. */
/*
 * Native kernel of CBF-DeGG-Flow Stage B (Section 4.6.5; Algorithm 2, KNOTPROJECT; Eq. 34).
 *
 * One call handles a batch of agents, each with N neighbour slots in d dimensions:
 *
 *   1. SHARES (Eq. 27, Remark 2, Lemmas 12-15), per pair: the estimation-inflated
 *      box, the one-tick reachable box, the class-K chain of Lemma 8 at the six
 *      distances it needs, the margins eps = T_c Lambda + eps^x + 4 rho^+ e_a,
 *      the inactivity certificates (I1), (I2) and the far-field test, and the
 *      share  g . u >= zeta  with  g = 2 dp^,  zeta = (beta^ + eps) / 2.
 *      Every expression is evaluated in the order of
 *      cma_vpa.safety.margins.reciprocal_shares, with the constants the Python
 *      code forms in Python floats passed in `prm`; built with
 *      -ffp-contract=off, the results are bitwise identical to the PyTorch path.
 *
 *   2. PROJECTION (Eq. 34), per agent, as cma_vpa.safety.qp_solvers.solve_stage_b_qp:
 *        - no active share: clip u^ to the box;
 *        - one: the closed form of Lemma 18 (breakpoint sort, O(d log d)),
 *          bitwise identical to project_box_halfspace;
 *        - two or more: Hildreth's dual coordinate ascent, warm-started with the
 *          previous tick's multipliers, in the row groups of stage_b_groups
 *          (shares one by one, then the upper and the lower box), polished by
 *          the primal-dual active-set step with the KKT test of _pdas_refine at
 *          the warm start and after sweeps 1, 2, 4, ...; elements still without
 *          a certificate are finished by enumerating the active sets of size
 *          <= d (d <= 3), which is exact whenever the QP is feasible. The input
 *          is then the exact minimizer, as in the PyTorch path (equal to
 *          rounding; the multipliers are a warm start only).
 *      Finally u is clamped to the box and every active share is checked
 *      against its original zeta (ok), exactly as _stage_b_verify.
 *
 * Elements the kernel cannot finish exactly (d > 3, or more rows than the
 * enumeration bound, and no certificate) are returned with optimal = 0; the
 * caller re-solves them with the PyTorch solver. No dynamic memory is used.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 199309L
#endif

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#define CMA_STAGE_B_ABI 1
#define SB_MAX_D 8
#define SB_MAX_ROWS 64          /* active shares + 2d rows of one QP */
#define SB_ENUM_MAX_ROWS 24     /* enumerate_max_rows of solve_stage_b_qp */
#define SB_POLISH_ITERS 4       /* polish_iters of solve_stage_b_qp */

/* indices of prm[]: constants computed in Python exactly as the PyTorch path forms them */
enum {
    P_A_MAX,      /* a_max                                       */
    P_VARSIGMA,   /* varsigma                                    */
    P_S2,         /* varsigma * varsigma                         */
    P_DELTA_MIN,  /* -(s * s) / (4 a)  (domain of alpha_1)       */
    P_X_TINY,     /* eps * s * s       (clamp of the radicand)   */
    P_CK,         /* 0.5 * varsigma ** 2  (k = a_max D - CK)     */
    P_LAMBDA_B,   /* lambda_b                                    */
    P_ABAR,       /* A_bar                                       */
    P_UBAR,       /* U_bar                                       */
    P_TC,         /* T_c                                         */
    P_ATC,        /* A_bar * T_c                                 */
    P_VMAX,       /* V_max                                       */
    P_VPMAX,      /* V_max + A_bar * T_c                         */
    P_VPTC,       /* (V_max + A_bar * T_c) * T_c                 */
    P_GP0,        /* 2 sqrt(d) u_inf                             */
    P_E_A,        /* e_a                                         */
    P_E_P,        /* e_p                                         */
    P_E_V,        /* e_v                                         */
    P_U_INF,      /* u_inf                                       */
    P_FEAS_TOL,   /* 1e4 eps (feas_tol of solve_stage_b_qp)      */
    P_TOL,        /* 1e3 eps (tol of hildreth)                   */
    P_COUNT
};

/* per-pair float outputs, field-major (field, B, N) */
enum { F_ZETA, F_EPS, F_EPS_DT, F_EPS_X, F_EPS_PSI, F_LAMBDA, F_RHO_PLUS, F_BETA, F_PSI1, F_PSI0, F_PSI,
       F_COUNT };
/* per-pair flags, field-major (flag, B, N), values 0 / 1 */
enum { B_ACTIVE, B_ILL, B_I1, B_I2, B_FAR, B_ADMISSION, B_COUNT };
/* per-element flags, field-major (2, B), values 0 / 1: ok, optimal */

int cma_stage_b_abi_version(void) { return CMA_STAGE_B_ABI; }

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ------------------------------------------------------------------------- */
/* shares                                                                     */
/* ------------------------------------------------------------------------- */
typedef struct { double X, cbar, a1p; int valid; } alpha_t;

/* cma_vpa.safety.hocbf._alpha_core (the terms the shares need) */
static void alpha_core(double rho, double delta, const double *p, alpha_t *t) {
    double a = p[P_A_MAX], s = p[P_VARSIGMA];
    double rad = 2.0 * a * delta + p[P_S2];
    double r = rad < p[P_X_TINY] ? p[P_X_TINY] : rad;
    double rho_safe = rho < DBL_MIN ? DBL_MIN : rho;
    t->valid = delta >= p[P_DELTA_MIN];
    t->X = sqrt(r);
    t->cbar = 2.0 * a * delta / (t->X + s);
    t->a1p = t->cbar / rho_safe + a / t->X;
}

static double dot_seq(const double *x, const double *y, int d) {
    double s = x[0] * y[0];
    for (int k = 1; k < d; ++k) s = s + x[k] * y[k];
    return s;
}

/* cma_vpa.safety.margins.reciprocal_shares for one pair */
static void pair_shares(const double *dp, const double *dv, int d, double D, int heard, const double *p,
                        double *g, double *f, int64_t stride, uint8_t *fl, int64_t fstride) {
    const double A = p[P_ABAR], U = p[P_UBAR], Tc = p[P_TC], lam = p[P_LAMBDA_B];
    const double e_p = p[P_E_P], e_v = p[P_E_V];
    double rho = sqrt(dot_seq(dp, dp, d));
    double m = dot_seq(dp, dv, d);
    double V2 = dot_seq(dv, dv, d);
    double V = sqrt(V2);

    /* Remark 2 and Lemma 13 */
    double dm = rho * e_v + V * e_p + e_p * e_v;
    double rho_lo = rho - e_p, rho_hi = rho + e_p;
    double V_lo = V - e_v;
    if (V_lo < 0.0) V_lo = 0.0;
    double V_hi = V + e_v;
    double V_plus = V_hi + p[P_ATC];
    double V_minus = V_lo - p[P_ATC];
    if (V_minus < 0.0) V_minus = 0.0;
    double rho_plus = rho_hi + V_plus * Tc;
    double rho_minus = rho_lo - V_plus * Tc;
    double m_minus = (m - dm) - Tc * rho_plus * A;
    double m_plus = (m + dm) + Tc * (V_plus * V_plus + rho_plus * A);
    double rho_far = rho_lo - p[P_VPTC];

    alpha_t t[6];
    const double R[6] = {rho, rho_lo, rho_hi, rho_minus, rho_plus, rho_far};
    for (int k = 0; k < 6; ++k) alpha_core(R[k], R[k] - D, p, &t[k]);
    double kk = p[P_A_MAX] * D - p[P_CK];
    double k2 = kk * kk;
    const double tiny = DBL_MIN;

    /* HOCBF at the estimate (Eq. 23-24) */
    double psi0 = (rho - D) * (rho + D);
    double a1_0 = 2.0 * rho * t[0].cbar;
    double psi1 = 2.0 * m + a1_0;
    double beta = -2.0 * V2 - 2.0 * t[0].a1p * m - lam * psi1;

    /* Lemma 12 */
    double rho_lo_s = rho_lo < tiny ? tiny : rho_lo;
    double X1 = t[1].X;
    double M_x = (0.75 * t[2].X + k2 / (X1 * X1 * X1)) / (2.0 * (rho_lo_s * rho_lo_s * rho_lo_s));
    double a1p1 = t[1].a1p;
    double G_v = 2.0 * V_hi + (a1p1 + lam) * rho_hi;
    double G_p = p[P_GP0] + 2.0 * M_x * rho_hi * rho_hi * V_hi + (a1p1 + lam) * V_hi + lam * a1p1 * rho_hi;
    double eps_x = t[1].valid ? 2.0 * (e_p * G_p + e_v * G_v) : INFINITY;
    double eps_psi = t[1].valid ? 2.0 * e_p * (V_hi + a1p1 * rho_hi) + 2.0 * e_v * rho_hi : INFINITY;

    /* Lemma 13 and Lemma 14 */
    double rho_m_s = rho_minus < tiny ? tiny : rho_minus;
    double X3 = t[3].X;
    double Mbar = (0.75 * t[4].X + k2 / (X3 * X3 * X3)) / (2.0 * (rho_m_s * rho_m_s * rho_m_s));
    double chi = m_minus < 0 ? t[3].a1p * m_minus : t[4].a1p * m_minus;
    double Vm2 = V_minus * V_minus;
    double mm = m_minus * m_minus, mp = m_plus * m_plus;
    double mx = (mm > mp || isnan(mm)) ? mm : mp;
    double Lam = 4.0 * V_plus * A + 2.0 * V_plus * U + 4.0 * Mbar * mx + 2.0 * t[3].a1p * rho_plus * A
                 - 2.0 * t[4].a1p * Vm2 - 2.0 * lam * (Vm2 - rho_plus * A + chi);
    if (t[3].valid) {
        if (Lam < 0.0) Lam = 0.0;
    } else {
        Lam = INFINITY;
    }
    double Psi = t[3].valid ? 2.0 * rho_plus * A - 2.0 * Vm2 - 2.0 * chi : INFINITY;
    int I1 = m_minus >= 0;
    double Psi_c = Psi < 0.0 ? 0.0 : Psi;
    int I2 = (psi1 - eps_psi) >= Tc * Psi_c;

    /* Lemma 15 at R = rho^ - e_p */
    double gamma = t[1].cbar - p[P_VMAX] - Tc * (1.0 + p[P_VPTC] / rho_lo_s) * (A + t[5].a1p * p[P_VPMAX]);
    int far = t[5].valid && (rho_lo > D) && (gamma >= 0.0);

    int certified = I1 || I2 || far;
    int active = heard && !certified;
    double eps_dt = Tc * Lam;
    double eps = eps_dt + eps_x + 4.0 * rho_plus * p[P_E_A];
    for (int k = 0; k < d; ++k) g[k] = active ? 2.0 * dp[k] : 0.0;
    f[F_ZETA * stride] = active ? 0.5 * (beta + eps) : 0.0;
    f[F_EPS * stride] = eps;
    f[F_EPS_DT * stride] = eps_dt;
    f[F_EPS_X * stride] = eps_x;
    f[F_EPS_PSI * stride] = eps_psi;
    f[F_LAMBDA * stride] = Lam;
    f[F_RHO_PLUS * stride] = rho_plus;
    f[F_BETA * stride] = beta;
    f[F_PSI1 * stride] = psi1;
    f[F_PSI0 * stride] = psi0;
    f[F_PSI * stride] = Psi;
    fl[B_ACTIVE * fstride] = (uint8_t)active;
    fl[B_ILL * fstride] = (uint8_t)(active && !isfinite(eps));
    fl[B_I1 * fstride] = (uint8_t)(heard && I1);
    fl[B_I2 * fstride] = (uint8_t)(heard && I2 && !I1);
    fl[B_FAR * fstride] = (uint8_t)(heard && far && !I1 && !I2);
    fl[B_ADMISSION * fstride] = (uint8_t)((rho_lo >= D) && I2);
}

/* ------------------------------------------------------------------------- */
/* Lemma 18: project_box_halfspace                                            */
/* ------------------------------------------------------------------------- */
static double clampd(double x, double lo, double hi) {   /* torch.clamp: NaN stays NaN */
    return x < lo ? lo : (x > hi ? hi : x);
}

static void box_halfspace(const double *uh, const double *g, double zeta, double lo, double hi, int d,
                          double *u_star, double *lam_star_out, double *lam_up, double *lam_lo, int *feas_out) {
    double u0[SB_MAX_D], enter[SB_MAX_D], leave[SB_MAX_D], g2[SB_MAX_D];
    int pos[SB_MAX_D], neg[SB_MAX_D], nz[SB_MAX_D];
    double ev[2 * SB_MAX_D], ds[2 * SB_MAX_D];
    const int ne = 2 * d;
    for (int k = 0; k < d; ++k) {
        double t = uh[k] > lo ? uh[k] : lo;                   /* torch.maximum(u_hat, lo) */
        if (isnan(uh[k])) t = uh[k];
        u0[k] = t < hi ? t : hi;                              /* torch.minimum(., hi) */
        if (isnan(t)) u0[k] = t;
        pos[k] = g[k] > 0;
        neg[k] = g[k] < 0;
        nz[k] = pos[k] || neg[k];
        double gs = nz[k] ? g[k] : 1.0;
        double t_lo = (lo - uh[k]) / gs, t_hi = (hi - uh[k]) / gs;
        enter[k] = nz[k] ? (pos[k] ? t_lo : t_hi) : INFINITY;
        leave[k] = nz[k] ? (pos[k] ? t_hi : t_lo) : INFINITY;
        g2[k] = g[k] * g[k];
    }
    double f0 = dot_seq(g, u0, d);
    double s0 = (nz[0] && enter[0] <= 0 && leave[0] > 0) ? g2[0] : 0.0;
    for (int k = 1; k < d; ++k) s0 = s0 + ((nz[k] && enter[k] <= 0 && leave[k] > 0) ? g2[k] : 0.0);
    for (int k = 0; k < d; ++k) {
        ev[k] = (nz[k] && enter[k] > 0) ? enter[k] : INFINITY;
        ev[d + k] = (nz[k] && leave[k] > 0) ? leave[k] : INFINITY;
        ds[k] = g2[k];
        ds[d + k] = -g2[k];
    }
    /* ascending sort of the 2d breakpoints (insertion sort; ties only reorder zero-length segments) */
    for (int i = 1; i < ne; ++i) {
        double e = ev[i], s = ds[i];
        int j = i - 1;
        while (j >= 0 && (ev[j] > e || (isnan(ev[j]) && !isnan(e)))) {      /* NaN last, as torch.sort */
            ev[j + 1] = ev[j];
            ds[j + 1] = ds[j];
            --j;
        }
        ev[j + 1] = e;
        ds[j + 1] = s;
    }
    double prev[2 * SB_MAX_D], seg[2 * SB_MAX_D], slope[2 * SB_MAX_D], f_at[2 * SB_MAX_D];
    int fin[2 * SB_MAX_D];
    double csum = 0.0, S = 0.0, last = 0.0;
    for (int k = 0; k < ne; ++k) {
        fin[k] = isfinite(ev[k]);
        double dsk = fin[k] ? ds[k] : 0.0;
        double lam_f = fin[k] ? ev[k] : 0.0;
        prev[k] = k == 0 ? 0.0 : last;
        seg[k] = fin[k] ? ev[k] - prev[k] : 0.0;
        slope[k] = s0 + (k == 0 ? 0.0 : csum);
        csum = k == 0 ? dsk : csum + dsk;
        double term = slope[k] * seg[k];
        S = k == 0 ? term : S + term;
        f_at[k] = f0 + S;
        last = lam_f;
    }
    int already = f0 >= zeta;
    int kstar = 0, any_hit = 0;
    for (int k = 0; k < ne; ++k) {
        if (fin[k] && f_at[k] >= zeta) {
            kstar = k;
            any_hit = 1;
            break;
        }
    }
    double f_k = f_at[kstar], s_k = slope[kstar], len_k = seg[kstar], prev_k = prev[kstar];
    double f_prev = f_k - s_k * len_k;
    double s_safe = s_k > 0 ? s_k : 1.0;
    double step = (zeta - f_prev) / s_safe;
    if (step < 0.0) step = 0.0;
    double lam_star = prev_k + step;
    double cap = prev_k + len_k;
    if (cap < lam_star || isnan(cap)) lam_star = cap;          /* torch.minimum */
    int feasible = already || any_hit;
    if (already) lam_star = 0.0;
    if (!feasible) lam_star = INFINITY;
    double lam_fin = feasible ? lam_star : 0.0;
    for (int k = 0; k < d; ++k) {
        double raw = uh[k] + lam_fin * g[k];
        double us = raw > lo ? raw : lo;
        if (isnan(raw)) us = raw;
        double u_c = us < hi ? us : hi;
        if (isnan(us)) u_c = us;
        double u_sup = pos[k] ? hi : (neg[k] ? lo : u0[k]);
        u_star[k] = feasible ? u_c : u_sup;
        double up = raw - hi, dn = lo - raw;
        lam_up[k] = feasible ? (up < 0.0 ? 0.0 : up) : 0.0;
        lam_lo[k] = feasible ? (dn < 0.0 ? 0.0 : dn) : 0.0;
    }
    *lam_star_out = lam_star;
    *feas_out = feasible;
}

/* ------------------------------------------------------------------------- */
/* small dense solves                                                         */
/* ------------------------------------------------------------------------- */
/* Gaussian elimination with partial pivoting on an n x n system (row-major, n <= 2 SB_MAX_D);
   returns 0 on success, 1 if a pivot is exactly zero (LAPACK's info > 0). */
static int gauss_solve(double *M, double *b, int n, int ld) {
    for (int c = 0; c < n; ++c) {
        int piv = c;
        double best = fabs(M[c * ld + c]);
        for (int r = c + 1; r < n; ++r) {
            double v = fabs(M[r * ld + c]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best == 0.0) return 1;
        if (piv != c) {
            for (int k = 0; k < n; ++k) {
                double t = M[c * ld + k];
                M[c * ld + k] = M[piv * ld + k];
                M[piv * ld + k] = t;
            }
            double t = b[c];
            b[c] = b[piv];
            b[piv] = t;
        }
        for (int r = c + 1; r < n; ++r) {
            double l = M[r * ld + c] / M[c * ld + c];
            for (int k = c + 1; k < n; ++k) M[r * ld + k] -= l * M[c * ld + k];
            b[r] -= l * b[c];
        }
    }
    for (int c = n - 1; c >= 0; --c) {
        double s = b[c];
        for (int k = c + 1; k < n; ++k) s -= M[c * ld + k] * b[k];
        b[c] = s / M[c * ld + c];
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* two or more active shares: Hildreth + polish + enumeration                 */
/* ------------------------------------------------------------------------- */
typedef struct {
    int m, n;
    double G[SB_MAX_ROWS][SB_MAX_D];
    double h[SB_MAX_ROWS];       /* sanitized: 0 on masked rows (hildreth's h_s) */
    double h_raw[SB_MAX_ROWS];   /* as built (enumerate_small_qp keeps rows with q = 0) */
    double q[SB_MAX_ROWS], qinv[SB_MAX_ROWS];
    int mask[SB_MAX_ROWS];
} rows_t;

static void row_values(const rows_t *R, const double *x, double *out) {
    for (int r = 0; r < R->m; ++r) out[r] = dot_seq(R->G[r], x, R->n) - R->h[r];
}

static int feasible_rows(const rows_t *R, const double *x, double feas_tol) {
    for (int r = 0; r < R->m; ++r) {
        if (!R->mask[r]) continue;
        double v = dot_seq(R->G[r], x, R->n) - R->h[r];
        if (!(v <= feas_tol * (1.0 + fabs(R->h[r])))) return 0;
    }
    return 1;
}

/* _pdas_refine: primal-dual active-set steps seeded by lam; returns 1 with (x, lam) on a KKT certificate */
static int pdas(const rows_t *R, const double *y, double *lam, double *x, double feas_tol, int iters) {
    const int m = R->m, n = R->n, kslots = m < 2 * n ? m : 2 * n;
    double c_y[SB_MAX_ROWS], r[SB_MAX_ROWS], lw[SB_MAX_ROWS], xw[SB_MAX_D];
    int A_prev[SB_MAX_ROWS];
    for (int i = 0; i < m; ++i) {
        c_y[i] = dot_seq(R->G[i], y, n) - R->h[i];
        lw[i] = R->mask[i] ? (lam[i] < 0.0 ? 0.0 : lam[i]) : 0.0;
        A_prev[i] = 0;
    }
    for (int c = 0; c < n; ++c) {
        double s = y[c];
        for (int i = 0; i < m; ++i) s -= R->G[i][c] * lw[i];
        xw[c] = s;
    }
    row_values(R, xw, r);
    for (int it = 0; it < (iters > 1 ? iters : 1); ++it) {
        int A[SB_MAX_ROWS], na = 0, same = 1;
        double score[SB_MAX_ROWS];
        for (int i = 0; i < m; ++i) {
            score[i] = lw[i] + r[i] * R->qinv[i];
            A[i] = R->mask[i] && score[i] > 0;
            na += A[i];
            if (A[i] != A_prev[i]) same = 0;
        }
        if (it > 0 && same) return 0;          /* a repeated working set reproduces the rejected point */
        memcpy(A_prev, A, sizeof(int) * (size_t)m);
        const int over = na > kslots;           /* more rows than slots: solve on the best, never accept */
        int idx[SB_MAX_ROWS], k = 0;
        /* slots in descending score (as torch.topk); the order only affects rounding */
        for (int i = 0; i < m; ++i) {
            if (!A[i]) continue;
            int j = k++;
            while (j > 0 && score[idx[j - 1]] < score[i]) {
                idx[j] = idx[j - 1];
                --j;
            }
            idx[j] = i;
        }
        if (k > kslots) k = kslots;
        double Q[2 * SB_MAX_D][2 * SB_MAX_D], M[(2 * SB_MAX_D) * (2 * SB_MAX_D)], rhs[2 * SB_MAX_D],
            mu[2 * SB_MAX_D];
        double dmax = 0.0;
        for (int a = 0; a < k; ++a) {
            for (int b = 0; b < k; ++b) Q[a][b] = dot_seq(R->G[idx[a]], R->G[idx[b]], n);
            if (Q[a][a] > dmax) dmax = Q[a][a];
            rhs[a] = c_y[idx[a]];
        }
        double ridge = 1e-13 * (1.0 + dmax);
        for (int a = 0; a < k; ++a) {
            for (int b = 0; b < k; ++b) M[a * k + b] = Q[a][b] + (a == b ? ridge : 0.0);
            mu[a] = rhs[a];
        }
        int singular = k > 0 ? gauss_solve(M, mu, k, k) : 0;
        for (int a = 0; a < k && !singular; ++a)
            if (!isfinite(mu[a])) singular = 1;
        if (singular) return 0;
        double xn[SB_MAX_D], rn[SB_MAX_ROWS], ln[SB_MAX_ROWS];
        for (int c = 0; c < n; ++c) {
            double s = y[c];
            for (int a = 0; a < k; ++a) s -= R->G[idx[a]][c] * mu[a];
            xn[c] = s;
        }
        row_values(R, xn, rn);
        memset(ln, 0, sizeof(double) * (size_t)m);
        for (int a = 0; a < k; ++a) ln[idx[a]] += mu[a];
        double res = 0.0, rmax = 0.0;
        int mu_ok = 1;
        for (int a = 0; a < k; ++a) {
            double s = -rhs[a];
            for (int b = 0; b < k; ++b) s += Q[a][b] * mu[b];
            if (fabs(s) > res) res = fabs(s);
            if (fabs(rhs[a]) > rmax) rmax = fabs(rhs[a]);
            if (!(mu[a] >= 0)) mu_ok = 0;
        }
        int feas = 1;
        for (int i = 0; i < m; ++i)
            if (R->mask[i] && !(rn[i] <= feas_tol * (1.0 + fabs(R->h[i])))) feas = 0;
        if (!over && mu_ok && feas && res <= feas_tol * (1.0 + rmax)) {
            memcpy(x, xn, sizeof(double) * (size_t)n);
            memcpy(lam, ln, sizeof(double) * (size_t)m);
            return 1;
        }
        memcpy(lw, ln, sizeof(double) * (size_t)m);
        memcpy(xw, xn, sizeof(double) * (size_t)n);
        memcpy(r, rn, sizeof(double) * (size_t)m);
    }
    return 0;
}

/* enumerate_small_qp: the feasible projection onto {G_S x = h_S}, |S| <= n, of least distance */
static int enumerate_qp(const rows_t *R, const double *y, double feas_tol, double *x_out) {
    const int m = R->m, n = R->n, kmax = n < m ? n : m;
    double best_obj = INFINITY;
    int found = 0;
    int S[SB_MAX_D];
    for (int size = 0; size <= kmax; ++size) {
        for (int i = 0; i < size; ++i) S[i] = i;
        for (;;) {
            double M[SB_MAX_D * SB_MAX_D], Q[SB_MAX_D][SB_MAX_D], mu[SB_MAX_D], c[SB_MAX_D], x[SB_MAX_D];
            int singular = 0;
            for (int a = 0; a < size; ++a) {
                for (int b = 0; b < size; ++b) {
                    Q[a][b] = dot_seq(R->G[S[a]], R->G[S[b]], n);
                    M[a * size + b] = Q[a][b];
                }
                c[a] = dot_seq(R->G[S[a]], y, n) - R->h_raw[S[a]];
                mu[a] = c[a];
            }
            if (size > 0) singular = gauss_solve(M, mu, size, size);
            for (int a = 0; a < size && !singular; ++a)
                if (!isfinite(mu[a])) singular = 1;
            if (!singular) {
                for (int col = 0; col < n; ++col) {
                    double s = y[col];
                    for (int a = 0; a < size; ++a) s -= R->G[S[a]][col] * mu[a];
                    x[col] = s;
                }
                int ok = 1;
                for (int r = 0; r < m && ok; ++r) {
                    double v = dot_seq(R->G[r], x, n) - R->h_raw[r];
                    if (!(v <= feas_tol * (1.0 + fabs(R->h_raw[r])))) ok = 0;
                }
                if (ok) {
                    double obj = 0.0;
                    for (int a = 0; a < size; ++a) {
                        double s = 0.0;
                        for (int b = 0; b < size; ++b) s += Q[a][b] * mu[b];
                        obj += mu[a] * s;
                    }
                    if (obj < best_obj || !found) {
                        best_obj = obj;
                        memcpy(x_out, x, sizeof(double) * (size_t)n);
                        found = 1;
                    }
                }
            }
            /* next combination of `size` rows in lexicographic order */
            int i = size - 1;
            while (i >= 0 && S[i] == m - size + i) --i;
            if (i < 0) break;
            ++S[i];
            for (int j = i + 1; j < size; ++j) S[j] = S[j - 1] + 1;
        }
    }
    return found;
}

/* rows of Eq. (34) for the active shares, Hildreth sweeps, polish, enumeration */
static void solve_many(const double *uh, const double *g, const double *zeta_t, const uint8_t *act, int N, int d,
                       const double *lam0, const double *prm, int max_sweeps, int enum_after,
                       double *u, double *lam_out, int *exact_out, int *sweeps_out) {
    const double u_inf = prm[P_U_INF], feas_tol = prm[P_FEAS_TOL], tol = prm[P_TOL];
    rows_t R;
    int cidx[SB_MAX_ROWS], k = 0;
    for (int j = 0; j < N; ++j)
        if (act[j]) cidx[k++] = j;
    R.m = k + 2 * d;
    R.n = d;
    for (int a = 0; a < k; ++a) {
        for (int c = 0; c < d; ++c) R.G[a][c] = -g[cidx[a] * d + c];
        R.h_raw[a] = -zeta_t[cidx[a]];
    }
    for (int c = 0; c < d; ++c) {
        for (int e = 0; e < d; ++e) {
            R.G[k + c][e] = c == e ? 1.0 : 0.0;
            R.G[k + d + c][e] = c == e ? -1.0 : 0.0;
        }
        R.h_raw[k + c] = u_inf;
        R.h_raw[k + d + c] = u_inf;
    }
    double lam[SB_MAX_ROWS], x[SB_MAX_D], hscale[SB_MAX_ROWS];
    for (int r = 0; r < R.m; ++r) {
        R.q[r] = dot_seq(R.G[r], R.G[r], d);
        R.mask[r] = R.q[r] > 0;
        R.h[r] = R.mask[r] ? R.h_raw[r] : 0.0;
        R.qinv[r] = R.mask[r] ? 1.0 / R.q[r] : 0.0;
        hscale[r] = 1.0 + fabs(R.h[r]);
        double l0 = r < k ? lam0[cidx[r]] : lam0[N + (r - k)];
        lam[r] = R.mask[r] ? (l0 < 0.0 ? 0.0 : l0) : 0.0;
    }
    for (int c = 0; c < d; ++c) {
        double s = uh[c];
        for (int r = 0; r < R.m; ++r) s -= R.G[r][c] * lam[r];
        x[c] = s;
    }
    const int enum_ok = d <= 3 && R.m <= SB_ENUM_MAX_ROWS;
    const int cap = enum_ok ? (max_sweeps < enum_after ? max_sweeps : enum_after) : max_sweeps;
    int polished = 0, done = 0, sweeps = 0, next_polish = 1;
    if (pdas(&R, uh, lam, x, feas_tol, SB_POLISH_ITERS)) polished = done = 1;
    while (sweeps < cap && !done) {
        double before[SB_MAX_ROWS];
        memcpy(before, lam, sizeof(double) * (size_t)R.m);
        /* groups: each share alone, then the d upper and the d lower box rows */
        for (int r = 0; r < R.m; ++r) {
            double viol = dot_seq(R.G[r], x, d) - R.h[r];
            double nl = lam[r] + viol * R.qinv[r];
            if (nl < 0.0) nl = 0.0;
            double dl = nl - lam[r];
            for (int c = 0; c < d; ++c) x[c] = x[c] - R.G[r][c] * dl;
            lam[r] = lam[r] + dl;
        }
        ++sweeps;
        double dmax = 0.0, lmax = 0.0;
        int feas = 1;
        for (int r = 0; r < R.m; ++r) {
            double v = dot_seq(R.G[r], x, d) - R.h[r];
            if (v < 0.0 || !R.mask[r]) v = 0.0;
            if (!(v <= feas_tol * hscale[r])) feas = 0;
            double dd = fabs(lam[r] - before[r]);
            if (dd > dmax) dmax = dd;
            if (lam[r] > lmax) lmax = lam[r];
        }
        if (feas && dmax <= tol * (1.0 + lmax)) done = 1;
        if (!done && (sweeps >= next_polish || sweeps >= cap)) {
            if (pdas(&R, uh, lam, x, feas_tol, SB_POLISH_ITERS)) polished = done = 1;
            while (next_polish <= sweeps) next_polish *= 2;
        }
    }
    if (!polished && pdas(&R, uh, lam, x, feas_tol, SB_POLISH_ITERS)) polished = 1;
    int exact = polished && feasible_rows(&R, x, feas_tol);
    if (!exact && enum_ok) {
        double xe[SB_MAX_D];
        if (enumerate_qp(&R, uh, feas_tol, xe)) {
            memcpy(x, xe, sizeof(double) * (size_t)d);
            exact = 1;
        }
    }
    memcpy(u, x, sizeof(double) * (size_t)d);
    for (int j = 0; j < N + 2 * d; ++j) lam_out[j] = 0.0;
    for (int a = 0; a < k; ++a) lam_out[cidx[a]] = lam[a];
    for (int r = k; r < R.m; ++r) lam_out[N + (r - k)] = lam[r];
    *exact_out = exact;
    *sweeps_out = sweeps;
}

/* ------------------------------------------------------------------------- */
/* entry point                                                                */
/* ------------------------------------------------------------------------- */
/*
 * Inputs (row-major, float64 unless noted):
 *   dp, dv (B, N, d); D (B, N); heard (B, N) uint8; u_hat (B, d); lam0 (B, N + 2d) (may be NULL);
 *   prm[P_COUNT].
 * Outputs:
 *   g (B, N, d); pf (F_COUNT, B, N); pb (B_COUNT, B, N) uint8 0/1;
 *   if do_qp: u (B, d), lam (B, N + 2d), eb (2, B) uint8 0/1 (ok, optimal), n_active (B) int64,
 *   method (B) int8, max_violation (B), info[2] int32: the largest number of Hildreth sweeps and the
 *   number of elements left without a certificate that the enumeration could not take (d > 3 or more
 *   than SB_ENUM_MAX_ROWS rows; the caller re-solves them); timing[2] (seconds in shares and
 *   projection) may be NULL.
 * Returns 0, or -1 on bad dimensions.
 */
int cma_stage_b(int B, int N, int d, const double *dp, const double *dv, const double *D, const uint8_t *heard,
                const double *u_hat, const double *lam0, const double *prm, int max_sweeps, int enum_after,
                int do_qp, double *g, double *pf, uint8_t *pb, double *u, double *lam, uint8_t *eb,
                int64_t *n_active, int8_t *method, double *max_violation, int32_t *info, double *timing) {
    if (B < 0 || N < 0 || d < 1 || d > SB_MAX_D || N + 2 * d > SB_MAX_ROWS) return -1;
    const int64_t BN = (int64_t)B * N;
    double t0 = timing ? now_s() : 0.0;
    for (int64_t e = 0; e < BN; ++e)
        pair_shares(dp + e * d, dv + e * d, d, D[e], heard[e] != 0, prm, g + e * d, pf + e, BN, pb + e, BN);
    double t1 = timing ? now_s() : 0.0;
    int max_sw = 0, unfinished = 0;
    if (do_qp) {
        const double u_inf = prm[P_U_INF], feas_tol = prm[P_FEAS_TOL];
        const int L = N + 2 * d;
        for (int b = 0; b < B; ++b) {
            const double *gb = g + (int64_t)b * N * d;
            const double *zb = pf + F_ZETA * BN + (int64_t)b * N;
            const uint8_t *ab = pb + B_ACTIVE * BN + (int64_t)b * N;
            double uh[SB_MAX_D], zt[SB_MAX_ROWS], ub[SB_MAX_D];
            uint8_t act[SB_MAX_ROWS];
            int bad = 0, nact = 0, first = -1;
            for (int c = 0; c < d; ++c) uh[c] = clampd(u_hat[(int64_t)b * d + c], -u_inf, u_inf);
            for (int j = 0; j < N; ++j) {
                const double *gj = gb + (int64_t)j * d;
                int finite = isfinite(zb[j]);
                for (int c = 0; c < d; ++c) finite = finite && isfinite(gj[c]);
                if (ab[j] && !finite) bad = 1;
                act[j] = (uint8_t)(ab[j] && finite);
                nact += act[j];
                if (act[j] && first < 0) first = j;
                double g1 = fabs(gj[0]);
                for (int c = 1; c < d; ++c) g1 = g1 + fabs(gj[c]);
                double zc = act[j] ? zb[j] : 0.0;
                double tau = 2.0 * feas_tol * (1.0 + fabs(zc) + g1 * (1.0 + u_inf));
                zt[j] = zc + tau;
            }
            double *lb = lam + (int64_t)b * L;
            int optimal = 1, sw = 0;
            int8_t meth = 0;
            for (int j = 0; j < L; ++j) lb[j] = 0.0;
            if (nact == 0) {
                memcpy(ub, uh, sizeof(double) * (size_t)d);
            } else if (nact == 1) {
                double ls, lup[SB_MAX_D], llo[SB_MAX_D];
                int feas;
                box_halfspace(uh, gb + (int64_t)first * d, zt[first], -u_inf, u_inf, d, ub, &ls, lup, llo, &feas);
                lb[first] = feas ? ls : 0.0;
                for (int c = 0; c < d; ++c) {
                    lb[N + c] = lup[c];
                    lb[N + d + c] = llo[c];
                }
                meth = 1;
            } else {
                static const double zeros[SB_MAX_ROWS] = {0};
                const double *l0 = lam0 ? lam0 + (int64_t)b * L : zeros;
                int exact;
                solve_many(uh, gb, zt, act, N, d, l0, prm, max_sweeps, enum_after, ub, lb, &exact, &sw);
                optimal = exact;
                meth = 2;
                if (!exact && !(d <= 3 && nact + 2 * d <= SB_ENUM_MAX_ROWS)) ++unfinished;
            }
            /* _stage_b_verify against the original zeta */
            double mv = 0.0;                   /* amax of non-negative violations; NaN propagates */
            int all_ok = 1;
            for (int c = 0; c < d; ++c) ub[c] = clampd(ub[c], -u_inf, u_inf);
            for (int j = 0; j < N; ++j) {
                double viol = 0.0;
                if (act[j]) {
                    double slack = dot_seq(gb + (int64_t)j * d, ub, d) - zb[j];
                    double ns = -slack;
                    viol = ns < 0.0 ? 0.0 : ns;
                }
                if (isnan(viol)) mv = viol;
                else if (!isnan(mv) && viol > mv) mv = viol;
                if (!(viol <= 0)) all_ok = 0;
            }
            int ok = !bad && all_ok;
            memcpy(u + (int64_t)b * d, ub, sizeof(double) * (size_t)d);
            eb[b] = (uint8_t)(ok ? 1 : 0);
            eb[B + b] = (uint8_t)((optimal && ok) ? 1 : 0);
            n_active[b] = nact;
            method[b] = meth;
            max_violation[b] = N > 0 ? mv : 0.0;
            if (sw > max_sw) max_sw = sw;
        }
    }
    if (info) {
        info[0] = max_sw;
        info[1] = unfinished;
    }
    if (timing) {
        timing[0] = t1 - t0;
        timing[1] = now_s() - t1;
    }
    return 0;
}
