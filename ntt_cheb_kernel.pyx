# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""
ntt_cheb_kernel.pyx
Kompilierter Cython-Kern (uint64_t, nogil) für:
  - iterative NTT & poly_mult_mod_cy
  - ntt_crt_mult_festkomma_cy (Garner-CRT in 64-Bit-Limbs)
  - clenshaw_eval_cy, cheb_colleague_matrix_cy, cheb_nullstellen_verfeinern_cy
"""

import numpy as np
from libc.stdint cimport uint64_t
from libc.stdlib cimport calloc, free
from libc.math cimport fabs, sqrt

cdef uint64_t P0 = 998244353
cdef uint64_t P1 = 1004535809
cdef uint64_t P2 = 469762049
cdef uint64_t G0 = 3
cdef uint64_t G1 = 3
cdef uint64_t G2 = 3
cdef uint64_t Q9 = 1000000000  # 10^9 = 1000^3

# Deklaration und Laufzeit-Berechnung getrennt
cdef uint64_t P01_HI
cdef uint64_t P01_LO
cdef uint64_t INV_P0_P1
cdef uint64_t INV_P01_P2

_p01 = 998244353 * 1004535809
P01_HI = _p01 // 1000000000
P01_LO = _p01 % 1000000000
INV_P0_P1 = pow(998244353, -1, 1004535809)
INV_P01_P2 = pow(_p01, -1, 469762049)


# ------------------------------------------------------------------------------
# NTT & CRT (nogil, rein uint64_t)
# ------------------------------------------------------------------------------

cdef inline uint64_t mod_pow(uint64_t base, uint64_t exp, uint64_t mod) noexcept nogil:
    cdef uint64_t res = 1
    base %= mod
    while exp > 0:
        if exp & 1:
            res = (res * base) % mod
        base = (base * base) % mod
        exp >>= 1
    return res


cdef void ntt_inplace(
    uint64_t* out, Py_ssize_t n, uint64_t mod, uint64_t g, bint invert
) noexcept nogil:
    cdef Py_ssize_t i, j = 0, bit, length, half, k
    cdef uint64_t tmp, w_len, w, u, v, inv_n

    if n <= 1:
        return

    # Bit-Reversal-Permutation
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            tmp = out[i]
            out[i] = out[j]
            out[j] = tmp

    length = 2
    while length <= n:
        w_len = mod_pow(g, (mod - 1) // <uint64_t>length, mod)
        if invert:
            w_len = mod_pow(w_len, mod - 2, mod)
        half = length >> 1
        i = 0
        while i < n:
            w = 1
            for k in range(half):
                u = out[i + k]
                v = (out[i + k + half] * w) % mod
                if u + v >= mod:
                    out[i + k] = u + v - mod
                else:
                    out[i + k] = u + v
                if u >= v:
                    out[i + k + half] = u - v
                else:
                    out[i + k + half] = u + mod - v
                w = (w * w_len) % mod
            i += length
        length <<= 1

    if invert:
        inv_n = mod_pow(<uint64_t>n, mod - 2, mod)
        for i in range(n):
            out[i] = (out[i] * inv_n) % mod


cdef void convolve_mod_ptr(
    const uint64_t* a, Py_ssize_t len_a,
    const uint64_t* b, Py_ssize_t len_b,
    uint64_t* fa, uint64_t* fb, Py_ssize_t n,
    uint64_t mod, uint64_t g
) noexcept nogil:
    cdef Py_ssize_t i
    for i in range(n):
        if i < len_a:
            fa[i] = a[i] % mod
        else:
            fa[i] = 0
        if i < len_b:
            fb[i] = b[i] % mod
        else:
            fb[i] = 0

    ntt_inplace(fa, n, mod, g, False)
    ntt_inplace(fb, n, mod, g, False)
    for i in range(n):
        fa[i] = (fa[i] * fb[i]) % mod
    ntt_inplace(fa, n, mod, g, True)


def poly_mult_mod_cy(a, b, uint64_t mod, uint64_t g):
    """Drop-in für poly_mult_mod (gibt eine Python-Liste zurück)."""
    cdef Py_ssize_t len_a = len(a)
    cdef Py_ssize_t len_b = len(b)
    if len_a == 0 or len_b == 0:
        return []

    cdef Py_ssize_t target = len_a + len_b - 1
    cdef Py_ssize_t n = 1
    while n < target:
        n <<= 1

    a_arr = np.ascontiguousarray(a, dtype=np.uint64)
    b_arr = np.ascontiguousarray(b, dtype=np.uint64)
    fa = np.empty(n, dtype=np.uint64)
    fb = np.empty(n, dtype=np.uint64)

    cdef uint64_t[::1] a_v = a_arr
    cdef uint64_t[::1] b_v = b_arr
    cdef uint64_t[::1] fa_v = fa
    cdef uint64_t[::1] fb_v = fb

    with nogil:
        convolve_mod_ptr(&a_v[0], len_a, &b_v[0], len_b, &fa_v[0], &fb_v[0], n, mod, g)

    return fa[:target].tolist()


def ntt_crt_mult_festkomma_cy(object x_int, object y_int, Py_ssize_t stellen):
    """
    Drop-in für ntt_crt_mult_festkomma:
    3 NTT-Faltungen + Garner-CRT + Basis-1000-Überträge komplett nogil in uint64_t.
    """
    if x_int == 0 or y_int == 0:
        return 0

    cdef bint neg = (x_int < 0) ^ (y_int < 0)
    cdef object xv = abs(x_int)
    cdef object yv = abs(y_int)

    a_list = []
    while xv > 0:
        a_list.append(xv % 1000)
        xv //= 1000
    b_list = []
    while yv > 0:
        b_list.append(yv % 1000)
        yv //= 1000

    cdef Py_ssize_t len_a = len(a_list)
    cdef Py_ssize_t len_b = len(b_list)
    cdef Py_ssize_t len_res = len_a + len_b - 1
    cdef Py_ssize_t n = 1
    while n < len_res:
        n <<= 1
    if n > (1 << 21):
        raise ValueError("Zahl zu gross für das kleinste NTT-Modul (max 2^21 Limbs).")

    cdef uint64_t* a_ptr = <uint64_t*>calloc(len_a, sizeof(uint64_t))
    cdef uint64_t* b_ptr = <uint64_t*>calloc(len_b, sizeof(uint64_t))
    cdef uint64_t* fa = <uint64_t*>calloc(n, sizeof(uint64_t))
    cdef uint64_t* fb = <uint64_t*>calloc(n, sizeof(uint64_t))
    cdef uint64_t* r0_buf = <uint64_t*>calloc(len_res, sizeof(uint64_t))
    cdef uint64_t* r1_buf = <uint64_t*>calloc(len_res, sizeof(uint64_t))
    cdef uint64_t* r2_buf = <uint64_t*>calloc(len_res, sizeof(uint64_t))
    cdef uint64_t* out_digits = <uint64_t*>calloc(len_res, sizeof(uint64_t))

    cdef Py_ssize_t i
    cdef uint64_t r0, r1, r2, d1, x1, t, t_mod_p2, d2, x2
    cdef uint64_t t_lo, t_hi, s0, s1, k1, k2
    cdef uint64_t c0 = 0, c1 = 0, c2 = 0

    try:
        if (a_ptr == NULL or b_ptr == NULL or fa == NULL or fb == NULL
                or r0_buf == NULL or r1_buf == NULL or r2_buf == NULL
                or out_digits == NULL):
            raise MemoryError()

        for i in range(len_a):
            a_ptr[i] = a_list[i]
        for i in range(len_b):
            b_ptr[i] = b_list[i]

        with nogil:
            convolve_mod_ptr(a_ptr, len_a, b_ptr, len_b, fa, fb, n, P0, G0)
            for i in range(len_res):
                r0_buf[i] = fa[i]

            convolve_mod_ptr(a_ptr, len_a, b_ptr, len_b, fa, fb, n, P1, G1)
            for i in range(len_res):
                r1_buf[i] = fa[i]

            convolve_mod_ptr(a_ptr, len_a, b_ptr, len_b, fa, fb, n, P2, G2)
            for i in range(len_res):
                r2_buf[i] = fa[i]

            # Garner-CRT + Übertragsauflösung in Basis 10^9 -> Ziffern Basis 1000
            for i in range(len_res):
                r0 = r0_buf[i]
                r1 = r1_buf[i]
                r2 = r2_buf[i]

                d1 = r1 - r0 if r1 >= r0 else r1 + P1 - r0
                x1 = (d1 * INV_P0_P1) % P1

                t = r0 + x1 * P0
                t_mod_p2 = t % P2
                d2 = r2 - t_mod_p2 if r2 >= t_mod_p2 else r2 + P2 - t_mod_p2
                x2 = (d2 * INV_P01_P2) % P2

                t_lo = t % Q9
                t_hi = t // Q9
                s0 = c0 + t_lo + x2 * P01_LO
                s1 = c1 + t_hi + x2 * P01_HI + (s0 // Q9)
                r0 = s0 % Q9
                k1 = s1 % Q9
                k2 = c2 + (s1 // Q9)

                out_digits[i] = r0 % 1000
                c0 = (r0 // 1000) + (k1 % 1000) * 1000000
                c1 = (k1 // 1000) + (k2 % 1000) * 1000000
                c2 = k2 // 1000

        ergebnis = int(c2) * 1000000000000000000 + int(c1) * 1000000000 + int(c0)
        for i in range(len_res - 1, -1, -1):
            ergebnis = ergebnis * 1000 + out_digits[i]
    finally:
        free(a_ptr)
        free(b_ptr)
        free(fa)
        free(fb)
        free(r0_buf)
        free(r1_buf)
        free(r2_buf)
        free(out_digits)

    ergebnis //= (10 ** stellen)
    return -ergebnis if neg else ergebnis


# ------------------------------------------------------------------------------
# Colleague-Matrix, Clenshaw & Verfeinerung (double, nogil)
# ------------------------------------------------------------------------------

cdef inline double _clenshaw_ptr(const double* a, Py_ssize_t n, double t) noexcept nogil:
    cdef double d_next = 0.0, d_next2 = 0.0, d_curr
    cdef Py_ssize_t k
    if n == 0:
        return 0.0
    for k in range(n - 1, 0, -1):
        d_curr = a[k] + 2.0 * t * d_next - d_next2
        d_next2 = d_next
        d_next = d_curr
    return a[0] + t * d_next - d_next2


def clenshaw_eval_cy(const double[::1] a_cheb, double t):
    cdef Py_ssize_t n = a_cheb.shape[0]
    if n == 0:
        return 0.0
    cdef double res
    with nogil:
        res = _clenshaw_ptr(&a_cheb[0], n, t)
    return res


def cheb_colleague_matrix_cy(const double[::1] a_cheb, double tol=1e-14, bint balanced=True):
    """Schneller Aufbau der (gebalancten) Colleague-Matrix in C."""
    cdef Py_ssize_t m = a_cheb.shape[0]
    cdef Py_ssize_t i, idx, n
    cdef double scale = 0.0, v, denom, s2

    for i in range(m):
        v = fabs(a_cheb[i])
        if v > scale:
            scale = v
    if scale == 0.0:
        return np.zeros((0, 0), dtype=np.float64)

    idx = m - 1
    while idx > 0 and fabs(a_cheb[idx]) <= tol * scale:
        idx -= 1
    n = idx
    if n <= 0:
        return np.zeros((0, 0), dtype=np.float64)

    C = np.zeros((n, n), dtype=np.float64)
    cdef double[:, ::1] C_v = C

    if n == 1:
        C_v[0, 0] = -a_cheb[0] / a_cheb[1]
        return C

    with nogil:
        C_v[0, 1] = 1.0
        for i in range(1, n - 1):
            C_v[i, i - 1] = 0.5
            C_v[i, i + 1] = 0.5
        C_v[n - 1, n - 2] = 0.5

        denom = 2.0 * a_cheb[n]
        for i in range(n):
            C_v[n - 1, i] -= a_cheb[i] / denom

        if balanced:
            s2 = sqrt(2.0)
            for i in range(n):
                C_v[0, i] /= s2
            for i in range(n):
                C_v[i, 0] *= s2

    return C


def cheb_nullstellen_verfeinern_cy(
    const double[::1] a0,
    const double[::1] a1,
    const double[::1] a2,
    const double[::1] a3,
    const double[::1] startwerte,
    int methode_id=1,   # 0=newton, 1=mod_newton, 2=halley, 3=householder
    int max_iter=8,
    double tol=1e-15
):
    """Nachverfeinerung beliebig vieler Nullstellen in C (nogil)."""
    cdef Py_ssize_t k = startwerte.shape[0]
    cdef Py_ssize_t n0 = a0.shape[0]
    cdef Py_ssize_t n1 = a1.shape[0]
    cdef Py_ssize_t n2 = a2.shape[0]
    cdef Py_ssize_t n3 = a3.shape[0]

    out = np.empty(k, dtype=np.float64)
    cdef double[::1] out_v = out

    cdef const double* p0 = NULL
    cdef const double* p1 = NULL
    cdef const double* p2 = NULL
    cdef const double* p3 = NULL
    if n0 > 0:
        p0 = &a0[0]
    if n1 > 0:
        p1 = &a1[0]
    if n2 > 0:
        p2 = &a2[0]
    if n3 > 0:
        p3 = &a3[0]

    cdef Py_ssize_t i
    cdef int it
    cdef double t, f0, f1, f2, f3, num, den, step, lim

    with nogil:
        for i in range(k):
            t = startwerte[i]
            for it in range(max_iter):
                f0 = _clenshaw_ptr(p0, n0, t)
                f1 = _clenshaw_ptr(p1, n1, t)
                if fabs(f0) <= tol:
                    break

                if methode_id == 0:  # newton
                    if f1 == 0.0:
                        break
                    step = f0 / f1
                elif methode_id == 1:  # mod_newton
                    f2 = _clenshaw_ptr(p2, n2, t)
                    den = f1 * f1 - f0 * f2
                    if den == 0.0:
                        break
                    step = (f0 * f1) / den
                elif methode_id == 2:  # halley
                    f2 = _clenshaw_ptr(p2, n2, t)
                    den = 2.0 * f1 * f1 - f0 * f2
                    if den == 0.0:
                        break
                    step = (2.0 * f0 * f1) / den
                else:  # householder (4. Ordnung)
                    f2 = _clenshaw_ptr(p2, n2, t)
                    f3 = _clenshaw_ptr(p3, n3, t)
                    num = 3.0 * f0 * (2.0 * f1 * f1 - f0 * f2)
                    den = 6.0 * (f1 * f1 * f1) - 6.0 * f0 * f1 * f2 + (f0 * f0) * f3
                    if den == 0.0:
                        break
                    step = num / den

                if fabs(step) > 0.25:
                    break
                t -= step
                lim = tol * (1.0 if fabs(t) < 1.0 else fabs(t))
                if fabs(step) <= lim:
                    break
            out_v[i] = t
    return out
