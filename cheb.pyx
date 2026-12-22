# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False
# distutils: language = c

import numpy as np
cimport numpy as cnp
from cython.parallel cimport prange
from libc.math cimport fabs, sqrt, cos, floor
from libc.stdint cimport uint64_t, uint32_t, int64_t
from libc.stdlib cimport malloc, free
from libc.string cimport memset

cdef double PI = 3.14159265358979323846

# Vorbereitete CRT-Konstanten (einmalig beim Import berechnet)
cdef object _CRT_M0 = 998244353
cdef object _CRT_M1 = 1004535809
cdef object _CRT_M2 = 469762049
cdef object _CRT_M = _CRT_M0 * _CRT_M1 * _CRT_M2
cdef object _CRT_B0 = (_CRT_M // _CRT_M0) * pow(_CRT_M // _CRT_M0, -1, _CRT_M0)
cdef object _CRT_B1 = (_CRT_M // _CRT_M1) * pow(_CRT_M // _CRT_M1, -1, _CRT_M1)
cdef object _CRT_B2 = (_CRT_M // _CRT_M2) * pow(_CRT_M // _CRT_M2, -1, _CRT_M2)
cdef object _TEN = 10
cdef uint64_t _U32_LIMIT = (<uint64_t>1) << 32
cdef uint64_t _U32_MAX = _U32_LIMIT - 1
cdef object _U32_LIMIT_OBJ = int(_U32_LIMIT)

# ---------------------------------------------------------------------------
# 1. NTT / Modulare Arithmetik (mit nogil + OpenMP für die 3 CRT-Module)
# ---------------------------------------------------------------------------

cdef inline uint64_t mod_pow(uint64_t base, uint64_t exp, uint64_t mod) noexcept nogil:
    if mod <= 1:
        return 0
    cdef uint64_t res = 1
    base %= mod
    while exp > 0:
        if exp & 1:
            res = (res * base) % mod
        base = (base * base) % mod
        exp >>= 1
    return res


cdef void ntt_inplace_nogil(uint64_t* data, Py_ssize_t n, uint64_t mod, uint64_t g, bint invert) noexcept nogil:
    """In-place Cooley-Tukey NTT ohne GIL."""
    cdef Py_ssize_t i, j, k, bit, length, half
    cdef uint64_t w_len, w, u, v, tmp

    if n <= 1:
        return

    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            tmp = data[i]
            data[i] = data[j]
            data[j] = tmp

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
                u = data[i + k]
                v = (data[i + k + half] * w) % mod
                if u + v >= mod:
                    data[i + k] = u + v - mod
                else:
                    data[i + k] = u + v
                if u >= v:
                    data[i + k + half] = u - v
                else:
                    data[i + k + half] = u + mod - v
                w = (w * w_len) % mod
            i += length
        length <<= 1


cdef int poly_mult_mod_nogil(
    const uint64_t* a_ptr,
    Py_ssize_t na,
    const uint64_t* b_ptr,
    Py_ssize_t nb,
    Py_ssize_t n,
    Py_ssize_t target,
    uint64_t mod,
    uint64_t g,
    uint64_t* out_ptr,
) noexcept nogil:
    """Multipliziert zwei Polynome modulo mod ohne GIL. Rueckgabe 0 bei Erfolg, -1 bei OOM, -2 bei mod == 0."""
    if mod == 0:
        return -2
    if mod == 1:
        if target > 0:
            memset(out_ptr, 0, target * sizeof(uint64_t))
        return 0
    cdef uint64_t* fa = <uint64_t*>malloc(n * sizeof(uint64_t))
    cdef uint64_t* fb = <uint64_t*>malloc(n * sizeof(uint64_t))
    if fa == NULL or fb == NULL:
        if fa != NULL:
            free(fa)
        if fb != NULL:
            free(fb)
        return -1

    memset(fa, 0, n * sizeof(uint64_t))
    memset(fb, 0, n * sizeof(uint64_t))

    cdef Py_ssize_t i
    for i in range(na):
        fa[i] = a_ptr[i] % mod
    for i in range(nb):
        fb[i] = b_ptr[i] % mod

    ntt_inplace_nogil(fa, n, mod, g, False)
    ntt_inplace_nogil(fb, n, mod, g, False)

    for i in range(n):
        fa[i] = (fa[i] * fb[i]) % mod

    ntt_inplace_nogil(fa, n, mod, g, True)
    cdef uint64_t inv_n = mod_pow(<uint64_t>n, mod - 2, mod)
    for i in range(target):
        out_ptr[i] = (fa[i] * inv_n) % mod

    free(fa)
    free(fb)
    return 0


def ntt_cy(object a_seq, object mod, uint64_t g, bint invert=False):
    """Iterative Cooley-Tukey NTT im endlichen Koerper F_mod."""
    cdef object mod_obj = int(mod)
    if mod_obj == 0:
        raise ValueError("mod muss != 0 sein.")
    if mod_obj < 0 or mod_obj >= _U32_LIMIT_OBJ:
        raise ValueError("mod muss im Bereich [1, 2^32 - 1] liegen (uint64-Ueberlaufsschutz).")
    cdef uint64_t mod_u64 = <uint64_t>mod_obj

    cdef Py_ssize_t n = len(a_seq)
    if n == 0:
        return np.empty(0, dtype=np.uint64)
    if (n & (n - 1)) != 0:
        raise ValueError("Laenge von a_seq muss eine Zweierpotenz sein.")
    if mod_u64 == 1:
        return np.zeros(n, dtype=np.uint64)
    if n == 1:
        return np.array([<uint64_t>(int(a_seq[0]) % mod_obj)], dtype=np.uint64)

    cdef cnp.ndarray[cnp.uint64_t, ndim=1] out = np.empty(n, dtype=np.uint64)
    cdef uint64_t[::1] out_view = out
    cdef Py_ssize_t i
    for i in range(n):
        out_view[i] = <uint64_t>(int(a_seq[i]) % mod_obj)

    ntt_inplace_nogil(&out_view[0], n, mod_u64, g, invert)
    return out


def poly_mult_mod(object a_seq, object b_seq, object mod, uint64_t g):
    """Multipliziert zwei Polynome exakt modulo mod mittels NTT."""
    cdef object mod_obj = int(mod)
    if mod_obj == 0:
        raise ValueError("mod muss != 0 sein.")
    if mod_obj < 0 or mod_obj >= _U32_LIMIT_OBJ:
        raise ValueError("mod muss im Bereich [1, 2^32 - 1] liegen (uint64-Ueberlaufsschutz).")
    cdef uint64_t mod_u64 = <uint64_t>mod_obj

    cdef Py_ssize_t na = len(a_seq)
    cdef Py_ssize_t nb = len(b_seq)
    if na == 0 or nb == 0:
        return np.empty(0, dtype=np.uint64)

    cdef Py_ssize_t target = na + nb - 1
    if mod_u64 == 1:
        return np.zeros(target, dtype=np.uint64)

    cdef Py_ssize_t n = 1
    while n < target:
        n <<= 1

    cdef cnp.ndarray[cnp.uint64_t, ndim=1] a_arr = np.empty(na, dtype=np.uint64)
    cdef cnp.ndarray[cnp.uint64_t, ndim=1] b_arr = np.empty(nb, dtype=np.uint64)
    cdef uint64_t[::1] av = a_arr
    cdef uint64_t[::1] bv = b_arr
    cdef Py_ssize_t i
    for i in range(na):
        av[i] = <uint64_t>(int(a_seq[i]) % mod_obj)
    for i in range(nb):
        bv[i] = <uint64_t>(int(b_seq[i]) % mod_obj)

    cdef cnp.ndarray[cnp.uint64_t, ndim=1] res = np.empty(target, dtype=np.uint64)
    cdef uint64_t[::1] rv = res
    cdef int rc = poly_mult_mod_nogil(&av[0], na, &bv[0], nb, n, target, mod_u64, g, &rv[0])
    if rc == -1:
        raise MemoryError("Speicherallokation in poly_mult_mod fehlgeschlagen.")
    if rc != 0:
        raise ValueError(f"Ungueltiger Aufruf von poly_mult_mod (Fehlercode {rc}).")
    return res


def ntt_crt_mult_festkomma_cy(object x_int, object y_int, Py_ssize_t stellen):
    """Multipliziert zwei beliebig grosse Festkommazahlen (Wert * 10**stellen) exakt via NTT + CRT (3 Module parallel)."""
    if x_int == 0 or y_int == 0:
        return 0

    cdef object ax = abs(x_int)
    cdef object ay = abs(y_int)
    cdef list a_list = []
    cdef list b_list = []
    while ax > 0:
        a_list.append(ax % 1000)
        ax //= 1000
    while ay > 0:
        b_list.append(ay % 1000)
        ay //= 1000

    cdef Py_ssize_t na = len(a_list)
    cdef Py_ssize_t nb = len(b_list)
    cdef Py_ssize_t target = na + nb - 1
    cdef Py_ssize_t n = 1
    while n < target:
        n <<= 1

    cdef cnp.ndarray[cnp.uint64_t, ndim=1] a_arr = np.array(a_list, dtype=np.uint64)
    cdef cnp.ndarray[cnp.uint64_t, ndim=1] b_arr = np.array(b_list, dtype=np.uint64)
    cdef uint64_t[::1] av = a_arr
    cdef uint64_t[::1] bv = b_arr

    cdef cnp.ndarray[cnp.uint64_t, ndim=1] r0 = np.empty(target, dtype=np.uint64)
    cdef cnp.ndarray[cnp.uint64_t, ndim=1] r1 = np.empty(target, dtype=np.uint64)
    cdef cnp.ndarray[cnp.uint64_t, ndim=1] r2 = np.empty(target, dtype=np.uint64)
    cdef uint64_t[::1] rv0 = r0
    cdef uint64_t[::1] rv1 = r1
    cdef uint64_t[::1] rv2 = r2

    cdef uint64_t mods[3]
    cdef uint64_t* outs[3]
    cdef int rc[3]
    mods[0] = 998244353
    mods[1] = 1004535809
    mods[2] = 469762049
    outs[0] = &rv0[0]
    outs[1] = &rv1[0]
    outs[2] = &rv2[0]
    rc[0] = 0
    rc[1] = 0
    rc[2] = 0

    cdef int idx
    if n >= 2048:
        with nogil:
            for idx in prange(3, schedule='static', num_threads=3):
                rc[idx] = poly_mult_mod_nogil(&av[0], na, &bv[0], nb, n, target, mods[idx], 3, outs[idx])
    else:
        for idx in range(3):
            rc[idx] = poly_mult_mod_nogil(&av[0], na, &bv[0], nb, n, target, mods[idx], 3, outs[idx])

    if rc[0] != 0 or rc[1] != 0 or rc[2] != 0:
        raise MemoryError("Speicherallokation in ntt_crt_mult_festkomma_cy fehlgeschlagen.")

    cdef Py_ssize_t i
    cdef object ergebnis = 0
    cdef object basis_potenz = 1
    cdef object uebertrag = 0
    cdef object wert, gesamt

    for i in range(target):
        wert = (rv0[i] * _CRT_B0 + rv1[i] * _CRT_B1 + rv2[i] * _CRT_B2) % _CRT_M
        gesamt = wert + uebertrag
        ergebnis += (gesamt % 1000) * basis_potenz
        uebertrag = gesamt // 1000
        basis_potenz *= 1000
    ergebnis += uebertrag * basis_potenz

    cdef int vz = -1 if ((x_int < 0) ^ (y_int < 0)) else 1
    return vz * (ergebnis // (_TEN ** stellen))


# ---------------------------------------------------------------------------
# 2. BBP-Reihe fuer Hexadezimalziffern von Pi
# ---------------------------------------------------------------------------

def bbp_s_cy(uint64_t j, uint64_t d):
    """Berechnet S_j(d) fuer die BBP-Formel."""
    if j == 0:
        raise ValueError("j muss >= 1 sein (sonst Division durch 0 bei k == 0).")
    if j > _U32_MAX:
        raise ValueError("j muss <= 2^32 - 1 sein (uint64-Ueberlaufsschutz in mod_pow).")
    if d > (_U32_MAX - j) // 8:
        raise ValueError("d zu gross: 8 * d + j muss < 2^32 bleiben (uint64-Ueberlaufsschutz in mod_pow).")
    cdef double s_val = 0.0
    cdef uint64_t k, r
    cdef double new_term
    for k in range(d + 1):
        r = 8 * k + j
        s_val += (<double>mod_pow(16, d - k, r)) / (<double>r)
        s_val -= floor(s_val)

    k = d + 1
    while True:
        new_term = (16.0 ** (<int64_t>d - <int64_t>k)) / (<double>(8 * k + j))
        if new_term < 1e-17:
            break
        s_val += new_term
        k += 1
    return s_val


# ---------------------------------------------------------------------------
# 3. Tschebyscheff-Kernel (Clenshaw, Matrizen, Verfeinerung)
# ---------------------------------------------------------------------------

cpdef double clenshaw_eval_cy(double[::1] a_cheb, double t) noexcept nogil:
    """Wertet eine Tschebyscheff-Reihe mittels Clenshaw-Rekursion aus."""
    cdef Py_ssize_t n = a_cheb.shape[0]
    if n == 0:
        return 0.0
    cdef double d_next = 0.0
    cdef double d_next2 = 0.0
    cdef double d_curr
    cdef Py_ssize_t k
    for k in range(n - 1, 0, -1):
        d_curr = a_cheb[k] + 2.0 * t * d_next - d_next2
        d_next2 = d_next
        d_next = d_curr
    return a_cheb[0] + t * d_next - d_next2


def cheb_trim_cy(double[::1] a_cheb, double tol=1e-14):
    cdef Py_ssize_t n = a_cheb.shape[0]
    if n == 0:
        return np.zeros(1, dtype=np.float64)
    cdef double scale = 0.0
    cdef double v
    cdef Py_ssize_t i, idx
    for i in range(n):
        v = fabs(a_cheb[i])
        if v > scale:
            scale = v
    if scale == 0.0:
        return np.zeros(1, dtype=np.float64)
    cdef double cutoff = tol * scale
    idx = n - 1
    while idx > 0 and fabs(a_cheb[idx]) <= cutoff:
        idx -= 1
    return np.asarray(a_cheb[:idx + 1]).copy()


def cheb_mul_cy(double[::1] a, double[::1] b):
    """Multipliziert zwei Tschebyscheff-Reihen exakt ueber T_i * T_j = 0.5*(T_{i+j} + T_{|i-j|})."""
    cdef Py_ssize_t na = a.shape[0]
    cdef Py_ssize_t nb = b.shape[0]
    if na == 0 or nb == 0:
        return np.zeros(1, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] c = np.zeros(na + nb - 1, dtype=np.float64)
    cdef double[::1] cv = c
    cdef Py_ssize_t i, j, d
    cdef double p
    for i in range(na):
        for j in range(nb):
            p = 0.5 * a[i] * b[j]
            cv[i + j] += p
            d = i - j if i >= j else j - i
            cv[d] += p
    return c


def cheb_eval_vektor_T_cy(double t, Py_ssize_t N):
    cdef cnp.ndarray[cnp.float64_t, ndim=1] T = np.empty(N, dtype=np.float64)
    cdef Py_ssize_t k
    if N > 0:
        T[0] = 1.0
    if N > 1:
        T[1] = t
    for k in range(2, N):
        T[k] = 2.0 * t * T[k - 1] - T[k - 2]
    return T


def cheb_vandermonde_matrix_cy(double[::1] t_vals, Py_ssize_t N):
    cdef Py_ssize_t m = t_vals.shape[0]
    cdef cnp.ndarray[cnp.float64_t, ndim=2] V = np.empty((m, N), dtype=np.float64)
    cdef double[:, ::1] Vv = V
    cdef Py_ssize_t i, k
    cdef double t
    for i in range(m):
        t = t_vals[i]
        if N > 0:
            Vv[i, 0] = 1.0
        if N > 1:
            Vv[i, 1] = t
        for k in range(2, N):
            Vv[i, k] = 2.0 * t * Vv[i, k - 1] - Vv[i, k - 2]
    return V


def cheb_zu_potenz_matrix_cy(Py_ssize_t N):
    cdef cnp.ndarray[cnp.float64_t, ndim=2] P = np.zeros((N, N), dtype=np.float64)
    cdef double[:, ::1] Pv = P
    cdef Py_ssize_t k, j
    if N > 0:
        Pv[0, 0] = 1.0
    if N > 1:
        Pv[1, 1] = 1.0
    for k in range(2, N):
        for j in range(k):
            if Pv[j, k - 1] != 0.0:
                Pv[j + 1, k] += 2.0 * Pv[j, k - 1]
        for j in range(k - 1):
            if Pv[j, k - 2] != 0.0:
                Pv[j, k] -= Pv[j, k - 2]
    return P


def potenz_zu_cheb_matrix_cy(Py_ssize_t N):
    cdef cnp.ndarray[cnp.float64_t, ndim=2] Q = np.zeros((N, N), dtype=np.float64)
    cdef double[:, ::1] Qv = Q
    cdef Py_ssize_t k, j
    cdef double val
    if N > 0:
        Qv[0, 0] = 1.0
    if N > 1:
        Qv[1, 1] = 1.0
    for k in range(2, N):
        for j in range(k):
            val = Qv[j, k - 1]
            if val != 0.0:
                if j == 0:
                    Qv[1, k] += val
                else:
                    Qv[j + 1, k] += 0.5 * val
                    Qv[j - 1, k] += 0.5 * val
    return Q


def cheb_ableit_matrix_cy(Py_ssize_t N):
    cdef cnp.ndarray[cnp.float64_t, ndim=2] D = np.zeros((N, N), dtype=np.float64)
    cdef double[:, ::1] Dv = D
    cdef Py_ssize_t k, j
    for k in range(N):
        for j in range(k + 1, N, 2):
            Dv[k, j] = <double>(j if k == 0 else 2 * j)
    return D


def cheb_mult_matrix_cy(double[::1] a_cheb):
    cdef Py_ssize_t N = a_cheb.shape[0]
    cdef cnp.ndarray[cnp.float64_t, ndim=2] M = np.zeros((N, N), dtype=np.float64)
    cdef double[:, ::1] Mv = M
    cdef Py_ssize_t i, j, d
    for j in range(N):
        for i in range(N):
            if i + j < N:
                Mv[i + j, j] += 0.5 * a_cheb[i]
            d = i - j if i >= j else j - i
            if d < N:
                Mv[d, j] += 0.5 * a_cheb[i]
    return M


def cheb_kollokation_matrix_cy(Py_ssize_t N):
    cdef cnp.ndarray[cnp.float64_t, ndim=2] C = np.empty((N, N), dtype=np.float64)
    cdef double[:, ::1] Cv = C
    cdef Py_ssize_t n, k
    cdef double theta, fak
    for k in range(N):
        theta = PI * (2 * k + 1) / (2.0 * N)
        for n in range(N):
            fak = 1.0 / N if n == 0 else 2.0 / N
            Cv[n, k] = fak * cos(n * theta)
    return C


def cheb_integrations_matrix_cy(Py_ssize_t N, bint quadratisch=False):
    cdef Py_ssize_t rows = N if quadratisch else N + 1
    cdef cnp.ndarray[cnp.float64_t, ndim=2] I_mat = np.zeros((rows, N), dtype=np.float64)
    cdef double[:, ::1] Iv = I_mat
    cdef Py_ssize_t k, j
    cdef double s
    if N >= 1 and rows > 1:
        Iv[1, 0] = 1.0
    if N >= 2 and rows > 2:
        Iv[2, 1] = 0.25
    for k in range(2, N):
        if k + 1 < rows:
            Iv[k + 1, k] = 1.0 / (2.0 * (k + 1))
        Iv[k - 1, k] = -1.0 / (2.0 * (k - 1))
    for j in range(N):
        s = 0.0
        for k in range(1, rows):
            if (k + 1) & 1:
                s -= Iv[k, j]
            else:
                s += Iv[k, j]
        Iv[0, j] = s
    return I_mat


def cheb_gewichtsvektor_T_cy(Py_ssize_t N):
    cdef cnp.ndarray[cnp.float64_t, ndim=1] w = np.zeros(N, dtype=np.float64)
    cdef Py_ssize_t k
    for k in range(0, N, 2):
        w[k] = 2.0 / (1.0 - <double>(k * k))
    return w


def clenshaw_curtis_gewichte_cy(Py_ssize_t N):
    cdef cnp.ndarray[cnp.float64_t, ndim=1] w = np.zeros(N, dtype=np.float64)
    if N <= 0:
        return w
    if N == 1:
        w[0] = 2.0
        return w
    cdef Py_ssize_t m = N - 1
    cdef Py_ssize_t j, k
    cdef double theta_j, s, b
    for j in range(N):
        theta_j = PI * j / m
        s = 1.0
        for k in range(1, m // 2 + 1):
            b = 1.0 if 2 * k == m else 2.0
            s -= b / (4.0 * k * k - 1.0) * cos(2.0 * k * theta_j)
        w[j] = (1.0 if (j == 0 or j == m) else 2.0) / m * s
    return w


def cheb_colleague_matrix_cy(double[::1] a_cheb, double tol=1e-14, bint balanced=False):
    cdef cnp.ndarray[cnp.float64_t, ndim=1] c = cheb_trim_cy(a_cheb, tol)
    cdef Py_ssize_t n = c.shape[0] - 1
    if n <= 0:
        return np.zeros((0, 0), dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=2] C = np.zeros((n, n), dtype=np.float64)
    cdef double[:, ::1] Cv = C
    cdef Py_ssize_t i
    cdef double inv_2cn = 1.0 / (2.0 * c[n])
    cdef double s2

    if n == 1:
        Cv[0, 0] = -c[0] / c[1]
    else:
        Cv[0, 1] = 1.0
        for i in range(1, n - 1):
            Cv[i, i - 1] = 0.5
            Cv[i, i + 1] = 0.5
        Cv[n - 1, n - 2] = 0.5
        for i in range(n):
            Cv[n - 1, i] -= c[i] * inv_2cn

    if balanced and n > 1:
        s2 = sqrt(2.0)
        for i in range(n):
            Cv[0, i] /= s2
        for i in range(n):
            Cv[i, 0] *= s2

    return C


def cheb_nullstellen_verfeinern_cy(
    double[::1] a0,
    double[::1] a1,
    double[::1] a2,
    double[::1] a3,
    double[::1] startwerte,
    int methode_id=2,
    int max_iter=8,
    double tol=1e-15,
):
    cdef Py_ssize_t m = startwerte.shape[0]
    cdef Py_ssize_t n0 = a0.shape[0]
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out = np.empty(m, dtype=np.float64)
    cdef double[::1] ov = out

    cdef double f_scale = 1.0
    cdef double v
    cdef Py_ssize_t i
    for i in range(n0):
        v = fabs(a0[i])
        if v > f_scale:
            f_scale = v

    cdef int it
    cdef double t, f0, f1, f2, f3, den, step
    for i in range(m):
        t = startwerte[i]
        for it in range(max_iter):
            f0 = clenshaw_eval_cy(a0, t)
            f1 = clenshaw_eval_cy(a1, t)
            if fabs(f0) <= tol * f_scale:
                break
            if methode_id == 0:
                if f1 == 0.0:
                    break
                step = f0 / f1
            elif methode_id == 1:
                f2 = clenshaw_eval_cy(a2, t)
                den = f1 * f1 - f0 * f2
                if den == 0.0:
                    break
                step = (f0 * f1) / den
            elif methode_id == 2:
                f2 = clenshaw_eval_cy(a2, t)
                den = 2.0 * f1 * f1 - f0 * f2
                if den == 0.0:
                    break
                step = (2.0 * f0 * f1) / den
            else:
                f2 = clenshaw_eval_cy(a2, t)
                f3 = clenshaw_eval_cy(a3, t)
                den = 6.0 * (f1 * f1 * f1) - 6.0 * f0 * f1 * f2 + (f0 * f0) * f3
                if den == 0.0:
                    break
                step = (3.0 * f0 * (2.0 * f1 * f1 - f0 * f2)) / den
            if fabs(step) > 0.25:
                break
            t -= step
            if fabs(step) <= tol * (fabs(t) if fabs(t) > 1.0 else 1.0):
                break
        ov[i] = t
    return out
