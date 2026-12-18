#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ntt_cheb_lib.py
Modulare Library für exakte NTT/CRT-Festkomma-Arithmetik, Tschebyscheff-
Lineare-Algebra, Power-/Gewichtsmatrizen, Colleague-Nullstellensuche,
bestimmte Integrale, Flächenbilanzen, DGL-Spektralkollokation & DSP.
================================================================================

Übersicht:
  1. Exakte NTT/CRT-Festkomma-Arithmetik (iteratives Cooley-Tukey NTT)
  2. Transzendente Funktionen in reinem Integer-Festkomma (ohne float)
  3. Pi-Algorithmen (komplett ohne Pi als Eingabe)
  4. Tschebyscheff-Algebra, Basis-/Power-Matrizen & exakte Reihen
  5. Nullstellensuche (Colleague, Balanced, Companion, Subdivision, NTT-Halley)
  6. Gewichtsvektoren T, bestimmte Integrale & Flächenbilanz
  7. DGL-Spektralkollokation & Digitale Signalverarbeitung (DSP)
  8. Diskrete werte für gängige Funktionen
================================================================================
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import TYPE_CHECKING, Any, Callable, Sequence
import numpy as np
from scipy.special import jv, iv, gamma

if TYPE_CHECKING:
    _cy: Any = None
    _HAS_CYTHON: bool = False
    _HAS_CY_EXT: bool = False
else:
    try:
        import ntt_cheb_kernel as _cy
        _HAS_CYTHON = True
        _HAS_CY_EXT = hasattr(_cy, "ntt_cy")
    except ImportError:
        _cy = None
        _HAS_CYTHON = False
        _HAS_CY_EXT = False


__all__ = [
    #   1: NTT & CRT
    "PRIMES", "ntt", "poly_mult_mod", "crt",
    "ntt_crt_mult_festkomma", "isqrt_festkomma", "format_festkomma",
    #   2: Transzendente Integer-Funktionen
    "sin_cos_ntt", "tan_ntt", "exp_ntt", "sinh_cosh_ntt",
    "artanh_ntt", "ln_ntt", "log10_ntt", "log_ntt",
    #   3: Pi
    "pi_newton_sin_ntt", "pi_ramanujan_ntt", "pi_chudnovsky_ntt", "bbp_hex_digit_pi",
    #   4: Tschebyscheff-Algebra, Power-Matrizen & Reihen
    "cheb_analyse", "cheb_analyse_lobatto", "clenshaw_eval", "clenshaw_eval_ntt",
    "cheb_trim", "cheb_add", "cheb_sub", "cheb_mul",
    "cheb_eval_vektor_T", "cheb_vandermonde_matrix",
    "cheb_zu_potenz_matrix", "potenz_zu_cheb_matrix",
    "cheb_zu_potenz", "potenz_zu_cheb",
    "cheb_ableit_matrix", "cheb_ableit_matrix_int",
    "cheb_mult_matrix", "cheb_kollokation_matrix",
    "cheb_reihe_ntt", "baue_cheb_dict",
    #   5: Nullstellensuche
    "NullstellenErgebnis",
    "cheb_colleague_matrix", "cheb_colleague_matrix_balanced",
    "cheb_companion_power_matrix", "cheb_nullstellen_verfeinern_float",
    "nullstellen_colleague", "nullstellen_subdivision", "eigenvals_ntt_cheb",
    #   6: Gewichtsvektoren, Integrale & Flächenbilanz
    "cheb_integrations_matrix", "cheb_gewichtsvektor_T",
    "cheb_intervall_gewichtsvektor", "clenshaw_curtis_gewichte",
    "cheb_integral_bestimmt", "cheb_integral_ntt",
    "Flächenbilanz", "cheb_flächenbilanz", "cheb_flächenbilanz_funktion",
    #   7: DGL & DSP
    "löse_dgl_1_ordnung", "löse_dgl_2_ordnung",
    "demo_dgl_und_integrale", "demo_dsp_und_filter",
]

#   1: NTT (NUMBER THEORETIC TRANSFORM) & CRT (CHINESISCHER RESTSATZ)

PRIMES: list[tuple[int, int]] = [
    (998244353, 3),    # 119 * 2^23 + 1, primitive Wurzel g = 3
    (1004535809, 3),   # 479 * 2^21 + 1, primitive Wurzel g = 3
    (469762049, 3),    #   7 * 2^26 + 1, primitive Wurzel g = 3
]

_CRT_MODULE = [p for p, _ in PRIMES]
_CRT_M = math.prod(_CRT_MODULE)
_CRT_BASIS = [
    (_CRT_M // m_i) * pow(_CRT_M // m_i, -1, m_i)
    for m_i in _CRT_MODULE
]


def ntt(a: Sequence[int], mod: int, g: int, invert: bool = False) -> list[int]:
    """
    Iterative Cooley-Tukey Number Theoretic Transform (NTT) in F_mod.
    Erwartet len(a) als Zweierpotenz; Division durch n erfolgt in poly_mult_mod.
    """
    n = len(a)
    if (
        _HAS_CY_EXT
        and n > 1
        and (n & (n - 1)) == 0
        and 0 < mod < (1 << 32)
        and 0 <= g < (1 << 64)
        and _ist_uint64_seq(a)
    ):
        return _cy.ntt_cy(a, int(mod), int(g), bool(invert))
    out = [int(x) % mod for x in a]
    if n <= 1:
        return out

    # Bit-Reversal-Permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            out[i], out[j] = out[j], out[i]

    length = 2
    while length <= n:
        w_len = pow(g, (mod - 1) // length, mod)
        if invert:
            w_len = pow(w_len, mod - 2, mod)
        half = length >> 1
        for i in range(0, n, length):
            w = 1
            for k in range(half):
                u = out[i + k]
                v = (out[i + k + half] * w) % mod
                out[i + k] = (u + v) % mod
                out[i + k + half] = (u - v) % mod
                w = (w * w_len) % mod
        length <<= 1

    return out


def _ist_uint64_seq(seq: Sequence[int]) -> bool:
    if isinstance(seq, np.ndarray):
        return seq.ndim == 1 and seq.dtype == np.uint64
    return all(isinstance(x, (int, np.integer)) and 0 <= x < (1 << 64) for x in seq)


def poly_mult_mod(a: Sequence[int], b: Sequence[int], mod: int, g: int) -> list[int]:
    """Multipliziert zwei ganzzahlige Koeffizientenvektoren exakt modulo mod."""
    if len(a) == 0 or len(b) == 0:
        return []
    if (
        _HAS_CYTHON
        and 0 < mod < (1 << 32)
        and 0 <= g < (1 << 64)
        and _ist_uint64_seq(a)
        and _ist_uint64_seq(b)
    ):
        return _cy.poly_mult_mod(a, b, int(mod), int(g))
    target = len(a) + len(b) - 1
    n = 1
    while n < target:
        n <<= 1

    fa = ntt(list(a) + [0] * (n - len(a)), mod, g)
    fb = ntt(list(b) + [0] * (n - len(b)), mod, g)
    fc = [(fa[i] * fb[i]) % mod for i in range(n)]

    c = ntt(fc, mod, g, invert=True)
    inv_n = pow(n, mod - 2, mod)
    return [(x * inv_n) % mod for x in c[:target]]


def crt(reste: Sequence[int], module: Sequence[int] | None = None) -> int:
    """Chinesischer Restsatz (CRT) für paarweise teilerfremde Module."""
    if module is None or list(module) == _CRT_MODULE:
        summe = 0
        for r_i, basis_i in zip(reste, _CRT_BASIS):
            summe = (summe + r_i * basis_i) % _CRT_M
        return summe

    M = math.prod(module)
    summe = 0
    for r_i, m_i in zip(reste, module):
        M_i = M // m_i
        summe = (summe + r_i * M_i * pow(M_i, -1, m_i)) % M
    return summe


def ntt_crt_mult_festkomma(x_int: int, y_int: int, stellen: int) -> int:
    """Multipliziert zwei Festkommazahlen (Wert * 10^stellen) via NTT + CRT."""
    if x_int == 0 or y_int == 0:
        return 0
    if _HAS_CYTHON and stellen >= 0:
        return _cy.ntt_crt_mult_festkomma_cy(int(x_int), int(y_int), int(stellen))

    def zu_vektor(val: int) -> list[int]:
        v = []
        while val > 0:
            v.append(val % 1000)  # Basis 1000: 3 Dezimalziffern pro Eintrag
            val //= 1000
        return v

    a = zu_vektor(abs(x_int))
    b = zu_vektor(abs(y_int))

    felder = [poly_mult_mod(a, b, p, g) for p, g in PRIMES]
    länge = len(felder[0])
    gefaltet = [crt([feld[i] for feld in felder]) for i in range(länge)]

    ergebnis = 0
    basis_potenz = 1
    übertrag = 0
    for wert in gefaltet:
        gesamt = wert + übertrag
        ergebnis += (gesamt % 1000) * basis_potenz
        übertrag = gesamt // 1000
        basis_potenz *= 1000
    ergebnis += übertrag * basis_potenz

    vorzeichen = -1 if (x_int < 0) ^ (y_int < 0) else 1
    return vorzeichen * (ergebnis // (10 ** stellen))


def isqrt_festkomma(a_int: int, stellen: int) -> int:
    """Exakte Festkomma-Quadratwurzel sqrt(a) ohne float (Ziel: x^2 = a_int * 10^stellen)."""
    if a_int < 0:
        raise ValueError("Wurzel aus negativer Zahl ist nicht reell.")
    if a_int == 0:
        return 0
    return math.isqrt(a_int * (10 ** stellen))


def format_festkomma(val_int: int, stellen: int, puffer: int = 0) -> str:
    """Schneidet den Puffer ab und formatiert als Dezimal-String."""
    val = abs(val_int) // (10 ** puffer)
    vz = "-" if val_int < 0 and val != 0 else ""
    s = str(val).zfill(stellen + 1)
    return vz + s[:-stellen] + "." + s[-stellen:]

#   2: TRANSZENDENTE FUNKTIONEN IN REINEM INTEGER-FESTKOMMA

def sin_cos_ntt(x_int: int, gesamt_stellen: int) -> tuple[int, int]:
    """Berechnet (sin(x), cos(x)) im exakten Integer-Festkommaformat."""
    if x_int == 0:
        return 0, 10 ** gesamt_stellen

    puffer = 20
    intern = gesamt_stellen + puffer
    skal = 10 ** puffer
    EINS = 10 ** intern

    negativ = x_int < 0
    r = abs(x_int) * skal

    k = 0
    while r > EINS // 100:
        r >>= 1
        k += 1

    r2 = ntt_crt_mult_festkomma(r, r, intern)
    cos_v, term_c = EINS, EINS
    sin_v, term_s = r, r
    m = 1

    while term_c != 0 or term_s != 0:
        if term_c != 0:
            term_c = -ntt_crt_mult_festkomma(term_c, r2, intern) // ((2 * m - 1) * (2 * m))
            cos_v += term_c
        if term_s != 0:
            term_s = -ntt_crt_mult_festkomma(term_s, r2, intern) // ((2 * m) * (2 * m + 1))
            sin_v += term_s
        m += 1

    for _ in range(k):
        cos_neu = (
            ntt_crt_mult_festkomma(cos_v, cos_v, intern)
            - ntt_crt_mult_festkomma(sin_v, sin_v, intern)
        )
        sin_neu = 2 * ntt_crt_mult_festkomma(sin_v, cos_v, intern)
        cos_v, sin_v = cos_neu, sin_neu

    sin_out = sin_v // skal
    cos_out = cos_v // skal
    return (-sin_out if negativ else sin_out), cos_out

def tan_ntt(x_int: int, gesamt_stellen: int) -> int:
    """Berechnet tan(x) = sin(x) / cos(x) im Integer-Festkommaformat."""
    s, c = sin_cos_ntt(x_int, gesamt_stellen)
    if c == 0:
        raise ZeroDivisionError("tan(x) hat hier eine Polstelle (cos(x) == 0).")
    return (s * (10 ** gesamt_stellen)) // c

def exp_ntt(x_int: int, gesamt_stellen: int) -> int:
    """Berechnet exp(x) via Halbierung + Taylor + Quadrierung im Festkommaformat."""
    if x_int == 0:
        return 10 ** gesamt_stellen

    puffer = 20
    intern = gesamt_stellen + puffer
    skal = 10 ** puffer
    EINS = 10 ** intern

    negativ = x_int < 0
    r = abs(x_int) * skal

    k = 0
    while r > EINS // 100:
        r >>= 1
        k += 1

    summe = EINS
    term = EINS
    m = 1
    while term != 0:
        term = ntt_crt_mult_festkomma(term, r, intern) // m
        summe += term
        m += 1

    for _ in range(k):
        summe = ntt_crt_mult_festkomma(summe, summe, intern)

    if negativ:
        summe = (EINS * EINS) // summe
    return summe // skal

def sinh_cosh_ntt(x_int: int, gesamt_stellen: int) -> tuple[int, int]:
    """Berechnet (sinh(x), cosh(x)) exakt aus exp(x)."""
    EINS = 10 ** gesamt_stellen
    e_pos = exp_ntt(x_int, gesamt_stellen)
    e_neg = (EINS * EINS) // e_pos
    return (e_pos - e_neg) // 2, (e_pos + e_neg) // 2

def artanh_ntt(x_int: int, gesamt_stellen: int) -> int:
    """
    Berechnet artanh(x) für |x| < 1 über die exakte Halbierungsformel
    artanh(x) = 2 * artanh(x / (1 + sqrt(1 - x^2))) und Taylor-Reihe.
    """
    if x_int == 0:
        return 0
    EINS_OUT = 10 ** gesamt_stellen
    if abs(x_int) >= EINS_OUT:
        raise ValueError("artanh(x) ist reell nur für |x| < 1 definiert.")

    puffer = 20
    intern = gesamt_stellen + puffer
    skal = 10 ** puffer
    EINS = 10 ** intern

    negativ = x_int < 0
    r = abs(x_int) * skal

    k = 0
    while r > EINS // 50:
        r2 = ntt_crt_mult_festkomma(r, r, intern)
        wurzel = isqrt_festkomma(EINS - r2, intern)
        r = (r * EINS) // (EINS + wurzel)
        k += 1

    r2 = ntt_crt_mult_festkomma(r, r, intern)
    summe = r
    potenz = r
    m = 1
    while True:
        potenz = ntt_crt_mult_festkomma(potenz, r2, intern)
        term = potenz // (2 * m + 1)
        if term == 0:
            break
        summe += term
        m += 1

    res = (summe << k) // skal
    return -res if negativ else res


def ln_ntt(x_int: int, gesamt_stellen: int) -> int:
    """Berechnet ln(x) für x > 0 über Zweierpotenz-Reduktion und artanh."""
    if x_int <= 0:
        raise ValueError("ln(x) ist reell nur für x > 0 definiert.")
    if x_int == 10 ** gesamt_stellen:
        return 0

    puffer = 20
    intern = gesamt_stellen + puffer
    skal = 10 ** puffer
    EINS = 10 ** intern

    r = x_int * skal
    k = 0
    while (r >> max(k, 0)) > 2 * EINS and k >= 0:
        k += 1
    if k > 0:
        r = r // (1 << k)
    else:
        while (r << (-k)) < EINS // 2:
            k -= 1
        r = r << (-k)

    # ln(r) = 2 * artanh((r - 1) / (r + 1)), mit |(r-1)/(r+1)| <= 1/3
    y = ((r - EINS) * EINS) // (r + EINS)
    res = 2 * artanh_ntt(y, intern)
    if k != 0:
        ln2 = 2 * artanh_ntt(EINS // 3, intern)
        res += k * ln2
    return res // skal


def log_ntt(x_int: int, basis_int: int, gesamt_stellen: int) -> int:
    """Berechnet log_basis(x) = ln(x) / ln(basis) im Festkommaformat."""
    ln_b = ln_ntt(basis_int, gesamt_stellen)
    if ln_b == 0:
        raise ValueError("Logarithmusbasis darf nicht 1 sein.")
    return (ln_ntt(x_int, gesamt_stellen) * (10 ** gesamt_stellen)) // ln_b


def log10_ntt(x_int: int, gesamt_stellen: int) -> int:
    """Berechnet log10(x) im Festkommaformat."""
    return log_ntt(x_int, 10 * (10 ** gesamt_stellen), gesamt_stellen)


#   3: PI BERECHNEN - KOMPLETT OHNE PI ALS EINGABE

def pi_newton_sin_ntt(stellen: int = 60, puffer: int = 20) -> tuple[str, int]:
    """3a) Pi als Nullstelle von sin_ntt(x) = 0 (kubische Konvergenz)."""
    gesamt = stellen + puffer
    EINS = 10 ** gesamt
    x = 3 * EINS

    iterationen = 0
    for i in range(1, 12):
        iterationen = i
        s, c = sin_cos_ntt(x, gesamt)
        step = (s * EINS) // c
        x -= step
        if abs(step) < 10 ** (puffer // 2):
            break

    return format_festkomma(x, stellen, puffer), iterationen


def pi_ramanujan_ntt(stellen: int = 60, puffer: int = 20) -> tuple[str, int]:
    """3b) Ramanujan-Reihe (~8 neue Stellen pro Term)."""
    gesamt = stellen + puffer
    EINS = 10 ** gesamt
    sqrt2 = isqrt_festkomma(2 * EINS, gesamt)

    summe = 0
    k = 0
    fak4k = 1
    fakk = 1
    pow396 = 1

    while True:
        term = (fak4k * (1103 + 26390 * k) * EINS) // ((fakk ** 4) * pow396)
        if term == 0:
            break
        summe += term

        k += 1
        for m in range(4 * (k - 1) + 1, 4 * k + 1):
            fak4k *= m
        fakk *= k
        pow396 *= 396 ** 4

    inv_pi = (2 * ntt_crt_mult_festkomma(sqrt2, summe, gesamt)) // 9801
    pi_val = (EINS * EINS) // inv_pi
    return format_festkomma(pi_val, stellen, puffer), k


def pi_chudnovsky_ntt(stellen: int = 60, puffer: int = 20) -> tuple[str, int]:
    """3c) Chudnovsky-Reihe (~14.18 neue Stellen pro Term)."""
    gesamt = stellen + puffer
    EINS = 10 ** gesamt
    sqrt_10005 = isqrt_festkomma(10005 * EINS, gesamt)

    summe = 0
    k = 0
    fak6k = 1
    fak3k = 1
    fakk = 1
    pow_c3 = 1
    c3 = 640320 ** 3

    while True:
        vz = -1 if (k & 1) else 1
        zähler = vz * fak6k * (545140134 * k + 13591409)
        nenner = fak3k * (fakk ** 3) * pow_c3
        term = (zähler * EINS) // nenner
        if term == 0:
            break
        summe += term

        k += 1
        for m in range(6 * (k - 1) + 1, 6 * k + 1):
            fak6k *= m
        for m in range(3 * (k - 1) + 1, 3 * k + 1):
            fak3k *= m
        fakk *= k
        pow_c3 *= c3

    pi_val = (426880 * sqrt_10005 * EINS) // summe
    return format_festkomma(pi_val, stellen, puffer), k


def bbp_hex_digit_pi(n: int, anzahl: int = 8) -> str:
    """3d) Bailey-Borwein-Plouffe (BBP): Hex-Ziffern von Pi ab Nachkommastelle n."""
    def s(j: int, d: int) -> float:
        if _HAS_CY_EXT and d >= 0 and (8 * d + j) < (1 << 32):
            return _cy.bbp_s_cy(int(j), int(d))
        s_val = 0.0
        for k in range(d + 1):
            r = 8 * k + j
            s_val = (s_val + pow(16, d - k, r) / r) % 1.0
        k = d + 1
        while True:
            new_term = (16.0 ** (d - k)) / (8 * k + j)
            if new_term < 1e-17:
                break
            s_val += new_term
            k += 1
        return s_val

    val = (4.0 * s(1, n) - 2.0 * s(4, n) - s(5, n) - s(6, n)) % 1.0
    hex_chars = "0123456789ABCDEF"
    out = []
    for _ in range(anzahl):
        val *= 16.0
        digit = int(val)
        out.append(hex_chars[digit])
        val -= digit
    return "".join(out)

#   4: TSCHEBYSCHEFF-ALGEBRA, POWER-MATRIZEN & EXAKTE REIHEN

def _t_zu_x(t: np.ndarray | float, a: float, b: float):
    return 0.5 * (a + b) + 0.5 * (b - a) * t

def _x_zu_t(x: np.ndarray | float, a: float, b: float):
    return (2.0 * x - (a + b)) / (b - a)

def cheb_analyse(f: Callable[[float], float], a: float, b: float, N: int) -> np.ndarray:
    """Tastet f an den N Gauss-Tschebyscheff-Knoten auf [a, b] ab -> [a_0..a_{N-1}]."""
    k = np.arange(N)
    theta = np.pi * (2 * k + 1) / (2 * N)
    x_k = _t_zu_x(np.cos(theta), a, b)
    f_vals = np.array([f(float(x)) for x in x_k], dtype=float)

    n = np.arange(N)[:, None]
    C = (2.0 / N) * np.cos(n * theta[None, :])
    C[0, :] *= 0.5
    return C @ f_vals

def cheb_analyse_lobatto(f: Callable[[float], float], a: float, b: float, N: int) -> np.ndarray:
    """
    Tschebyscheff-Koeffizienten [a_0..a_N] an den N+1 Gauss-Lobatto-Knoten
    x_j = cos(pi * j / N) (passend zu clenshaw_curtis_gewichte(N)).
    """
    j = np.arange(N + 1)
    x_j = _t_zu_x(np.cos(np.pi * j / N), a, b)
    f_vals = np.array([f(float(x)) for x in x_j], dtype=float)

    eps = np.ones(N + 1)
    eps[0] = 0.5
    eps[N] = 0.5
    fw = f_vals * eps

    k = np.arange(N + 1)[:, None]
    coeffs = (2.0 / N) * (np.cos(np.pi * k * j[None, :] / N) @ fw)
    coeffs *= eps
    return coeffs


def clenshaw_eval(a_cheb: Sequence[float] | np.ndarray, t: float | complex):
    """Clenshaw-Algorithmus in O(N) für sum a_k * T_k(t)."""
    n = len(a_cheb)
    if n == 0:
        return 0.0
    if (
        _HAS_CYTHON
        and isinstance(a_cheb, np.ndarray)
        and a_cheb.ndim == 1
        and a_cheb.dtype == np.float64
        and a_cheb.flags.c_contiguous
        and isinstance(t, (int, float, np.integer, np.floating))
    ):
        return _cy.clenshaw_eval_cy(a_cheb, float(t))
    d_next = 0.0
    d_next2 = 0.0
    for k in range(n - 1, 0, -1):
        d_curr = a_cheb[k] + 2.0 * t * d_next - d_next2
        d_next2 = d_next
        d_next = d_curr
    return a_cheb[0] + t * d_next - d_next2

def clenshaw_eval_ntt(a_int: Sequence[int], t_int: int, gesamt_stellen: int) -> int:
    """Exakter Clenshaw-Algorithmus im Integer-Festkommaformat via NTT + CRT."""
    if not a_int:
        return 0
    d_next = 0
    d_next2 = 0
    for k in range(len(a_int) - 1, 0, -1):
        td = ntt_crt_mult_festkomma(t_int, d_next, gesamt_stellen)
        d_curr = a_int[k] + 2 * td - d_next2
        d_next2 = d_next
        d_next = d_curr
    return a_int[0] + ntt_crt_mult_festkomma(t_int, d_next, gesamt_stellen) - d_next2

def cheb_trim(a_cheb: Sequence[float] | np.ndarray, tol: float = 1e-14) -> np.ndarray:
    """Entfernt numerische Führungsnullen relativ zur Maximalamplitude."""
    if _HAS_CY_EXT:
        c_arr = np.ascontiguousarray(a_cheb, dtype=np.float64)
        if c_arr.ndim == 1:
            return _cy.cheb_trim_cy(c_arr, float(tol))
    c = np.asarray(a_cheb, dtype=float)
    if c.size == 0:
        return np.array([0.0], dtype=float)
    scale = float(np.max(np.abs(c)))
    if scale == 0.0:
        return np.array([0.0], dtype=float)
    cutoff = tol * scale
    idx = len(c) - 1
    while idx > 0 and abs(c[idx]) <= cutoff:
        idx -= 1
    return c[:idx + 1].copy()


def cheb_add(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> np.ndarray:
    """Addiert zwei Tschebyscheff-Vektoren beliebiger Länge."""
    n = max(len(a), len(b))
    res = np.zeros(n, dtype=float)
    res[:len(a)] += a
    res[:len(b)] += b
    return res


def cheb_sub(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> np.ndarray:
    """Subtrahiert zwei Tschebyscheff-Vektoren beliebiger Länge."""
    return cheb_add(a, -np.asarray(b, dtype=float))


def cheb_mul(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> np.ndarray:
    """Multipliziert zwei Tschebyscheff-Vektoren über T_i*T_j = 0.5*(T_{i+j} + T_|i-j|)."""
    if _HAS_CY_EXT and len(a) > 0 and len(b) > 0:
        a_arr = np.ascontiguousarray(a, dtype=np.float64)
        b_arr = np.ascontiguousarray(b, dtype=np.float64)
        if a_arr.ndim == 1 and b_arr.ndim == 1:
            return _cy.cheb_mul_cy(a_arr, b_arr)
    res = np.zeros(len(a) + len(b) - 1, dtype=float)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            prod = 0.5 * ai * bj
            res[i + j] += prod
            res[abs(i - j)] += prod
    return res


def cheb_eval_vektor_T(t: float | complex, N: int) -> np.ndarray:
    """Basisvektor T(t) = [T_0(t), T_1(t), ..., T_{N-1}(t)]."""
    if _HAS_CY_EXT and N >= 0 and isinstance(t, (int, float, np.integer, np.floating)):
        return _cy.cheb_eval_vektor_T_cy(float(t), int(N))
    dtype = complex if isinstance(t, complex) else float
    v = np.empty(N, dtype=dtype)
    if N > 0:
        v[0] = 1.0
    if N > 1:
        v[1] = t
    for k in range(2, N):
        v[k] = 2.0 * t * v[k - 1] - v[k - 2]
    return v

def cheb_vandermonde_matrix(t_punkte: Sequence[float] | np.ndarray, N: int) -> np.ndarray:
    """
    Auswertungs-/Basismatrix T mit Einträgen T_{i,k} = T_k(t_i).
    Damit gilt f(t_i) = (T @ a)_i.
    """
    if _HAS_CY_EXT and N >= 0:
        t_arr = np.ascontiguousarray(t_punkte, dtype=np.float64)
        if t_arr.ndim == 1:
            return _cy.cheb_vandermonde_matrix_cy(t_arr, int(N))
    t = np.asarray(t_punkte, dtype=float)
    T = np.empty((len(t), N), dtype=float)
    if N > 0:
        T[:, 0] = 1.0
    if N > 1:
        T[:, 1] = t
    for k in range(2, N):
        T[:, k] = 2.0 * t * T[:, k - 1] - T[:, k - 2]
    return T

def cheb_zu_potenz_matrix(N: int, exakt_int: bool = False) -> np.ndarray:
    """
    Power-Matrix P (NxN): Wandelt Tschebyscheff-Koeffizienten a in aufsteigende
    Monom-/Potenzkoeffizienten p = [p_0, ..., p_{N-1}] um: p = P @ a.
    """
    if _HAS_CY_EXT and not exakt_int and N >= 0:
        return _cy.cheb_zu_potenz_matrix_cy(int(N))
    dtype = object if exakt_int else float
    P = np.zeros((N, N), dtype=dtype)
    zero, one, two = (0, 1, 2) if exakt_int else (0.0, 1.0, 2.0)
    if N > 0:
        P[0, 0] = one
    if N > 1:
        P[1, 1] = one
    for k in range(2, N):
        for j in range(k):
            if P[j, k - 1] != zero:
                P[j + 1, k] += two * P[j, k - 1]
        for j in range(k - 1):
            if P[j, k - 2] != zero:
                P[j, k] -= P[j, k - 2]
    return P

def potenz_zu_cheb_matrix(N: int, exakte_brüche: bool = False) -> np.ndarray:
    """
    Inverse Power-Matrix Q = P^{-1} (NxN): Wandelt aufsteigende Monomkoeffizienten
    [p_0, ..., p_{N-1}] in Tschebyscheff-Koeffizienten um: a = Q @ p.
    """
    if _HAS_CY_EXT and not exakte_brüche and N >= 0:
        return _cy.potenz_zu_cheb_matrix_cy(int(N))
    if exakte_brüche:
        Q = np.full((N, N), Fraction(0), dtype=object)
        one, half = Fraction(1), Fraction(1, 2)
    else:
        Q = np.zeros((N, N), dtype=float)
        one, half = 1.0, 0.5

    if N > 0:
        Q[0, 0] = one
    if N > 1:
        Q[1, 1] = one
    for k in range(2, N):
        for j in range(k):
            val = Q[j, k - 1]
            if val != 0:
                if j == 0:
                    Q[1, k] += val
                else:
                    Q[j + 1, k] += half * val
                    Q[j - 1, k] += half * val
    return Q


def cheb_zu_potenz(a_cheb: Sequence[float] | np.ndarray) -> np.ndarray:
    """Konvertiert [a_0..a_{N-1}] in aufsteigende Potenzkoeffizienten [p_0..p_{N-1}]."""
    a = np.asarray(a_cheb, dtype=float)
    return cheb_zu_potenz_matrix(len(a)) @ a

def potenz_zu_cheb(p_monom: Sequence[float] | np.ndarray) -> np.ndarray:
    """Konvertiert aufsteigende Potenzkoeffizienten [p_0..p_{N-1}] nach Tschebyscheff."""
    p = np.asarray(p_monom, dtype=float)
    return potenz_zu_cheb_matrix(len(p)) @ p

def cheb_ableit_matrix(N: int) -> np.ndarray:
    """Exakte NxN-Ableitungsmatrix D im Tschebyscheff-Raum: a' = D @ a."""
    if _HAS_CY_EXT and N >= 0:
        return _cy.cheb_ableit_matrix_cy(int(N))
    D = np.zeros((N, N), dtype=float)
    for k in range(N):
        for j in range(k + 1, N, 2):
            D[k, j] = float(j if k == 0 else 2 * j)
    return D

def cheb_ableit_matrix_int(N: int) -> list[list[int]]:
    """Rein ganzzahlige NxN-Ableitungsmatrix D für float-freie NTT-Rechnungen."""
    D = [[0] * N for _ in range(N)]
    for k in range(N):
        for j in range(k + 1, N, 2):
            D[k][j] = j if k == 0 else 2 * j
    return D

def _matvec_int(M: list[list[int]], v: Sequence[int]) -> list[int]:
    return [sum(row[j] * v[j] for j in range(len(v)) if row[j] != 0) for row in M]

def cheb_mult_matrix(a_cheb: Sequence[float] | np.ndarray) -> np.ndarray:
    """Toeplitz-plus-Hankel-Matrix M_a: M_a @ b = Koeffizienten von (a * b)."""
    if _HAS_CY_EXT:
        a_arr = np.ascontiguousarray(a_cheb, dtype=np.float64)
        if a_arr.ndim == 1:
            return _cy.cheb_mult_matrix_cy(a_arr)
    N = len(a_cheb)
    M = np.zeros((N, N), dtype=float)
    for j in range(N):
        for i in range(N):
            if i + j < N:
                M[i + j, j] += 0.5 * a_cheb[i]
            idx_diff = abs(i - j)
            if idx_diff < N:
                M[idx_diff, j] += 0.5 * a_cheb[i]
    return M

def cheb_kollokation_matrix(N: int) -> tuple[np.ndarray, np.ndarray]:
    """Tschebyscheff-Differentiationsmatrix D_N im Ortsraum (Gauss-Lobatto)."""
    if _HAS_CY_EXT and N >= 1:
        return _cy.cheb_kollokation_matrix_cy(int(N))
    j = np.arange(N + 1)
    x = np.cos(np.pi * j / N)
    c = np.ones(N + 1)
    c[0] = 2.0
    c[N] = 2.0
    c *= (-1.0) ** j

    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = (c[:, None] / c[None, :]) / (dX + np.eye(N + 1))
    D -= np.diag(np.sum(D, axis=1))
    return D, x

def cheb_reihe_ntt(name: str, N: int, gesamt_stellen: int) -> list[int]:
    """
    Erzeugt die ersten N Tschebyscheff-Koeffizienten [a_0, ..., a_{N-1}] auf
    [-1, 1] komplett float-frei als Integer-Festkommazahlen (Skalierung 10^gesamt_stellen).
    """
    EINS = 10 ** gesamt_stellen
    key = name.strip().lower().replace(" ", "")

    if key in ("1",):
        a = [0] * N
        if N > 0:
            a[0] = EINS
        return a
    if key in ("x", "t"):
        a = [0] * N
        if N > 1:
            a[1] = EINS
        return a
    if key in ("x^2", "t^2"):
        a = [0] * N
        if N > 0:
            a[0] = EINS // 2
        if N > 2:
            a[2] = EINS // 2
        return a
    if key in ("x^3", "t^3"):
        a = [0] * N
        if N > 1:
            a[1] = (3 * EINS) // 4
        if N > 3:
            a[3] = EINS // 4
        return a

    if key in ("sin", "sin(x)", "sin(t)", "cos", "cos(x)", "cos(t)"):
        # Miller-Rückwärtsrekursion für J_k(1)
        M = max(N + 40, N + gesamt_stellen)
        J = [0] * (M + 2)
        J[M] = EINS
        for k in range(M, 0, -1):
            J[k - 1] = 2 * k * J[k] - J[k + 1]
        norm = J[0] + 2 * sum(J[2:M + 1:2])
        a = [0] * N
        if key.startswith("cos"):
            if N > 0:
                a[0] = (J[0] * EINS) // norm
            for m in range(1, (N + 1) // 2):
                vz = -1 if (m & 1) else 1
                a[2 * m] = (vz * 2 * J[2 * m] * EINS) // norm
        else:
            for m in range(N // 2):
                vz = -1 if (m & 1) else 1
                a[2 * m + 1] = (vz * 2 * J[2 * m + 1] * EINS) // norm
        return a

    if key in ("exp", "exp(x)", "exp(t)", "sinh", "sinh(x)", "sinh(t)", "cosh", "cosh(x)", "cosh(t)"):
        # Miller-Rückwärtsrekursion für I_k(1)
        M = max(N + 40, N + gesamt_stellen)
        I = [0] * (M + 2)
        I[M] = EINS
        for k in range(M, 0, -1):
            I[k - 1] = 2 * k * I[k] + I[k + 1]
        e_val, term, idx = EINS, EINS, 1
        while term != 0:
            term //= idx
            e_val += term
            idx += 1
        raw_sum = I[0] + 2 * sum(I[1:M + 1])
        a = [0] * N
        for k in range(N):
            val = (I[k] * e_val) // raw_sum
            if k > 0:
                val *= 2
            if key.startswith("exp"):
                a[k] = val
            elif key.startswith("cosh") and k % 2 == 0:
                a[k] = val
            elif key.startswith("sinh") and k % 2 == 1:
                a[k] = val
        return a

    if key in ("arctan", "arctan(x)", "arctan(t)"):
        r = isqrt_festkomma(2 * EINS, gesamt_stellen) - EINS
        r2 = ntt_crt_mult_festkomma(r, r, gesamt_stellen)
        potenz = r
        a = [0] * N
        for m in range(N // 2):
            vz = -1 if (m & 1) else 1
            a[2 * m + 1] = (vz * 2 * potenz) // (2 * m + 1)
            potenz = ntt_crt_mult_festkomma(potenz, r2, gesamt_stellen)
        return a

    if key in ("1/(t+2)", "1/(x+2)"):
        s3 = isqrt_festkomma(3 * EINS, gesamt_stellen)
        q = 2 * EINS - s3
        inv_s3 = (EINS * EINS) // s3
        potenz = EINS
        a = [0] * N
        for k in range(N):
            vz = -1 if (k & 1) else 1
            faktor = 1 if k == 0 else 2
            a[k] = vz * faktor * ntt_crt_mult_festkomma(inv_s3, potenz, gesamt_stellen)
            potenz = ntt_crt_mult_festkomma(potenz, q, gesamt_stellen)
        return a

    if key in ("ln(t+2)", "ln(x+2)", "log10(t+2)", "log10(x+2)"):
        s3 = isqrt_festkomma(3 * EINS, gesamt_stellen)
        r = 2 * EINS - s3
        a = [0] * N
        if N > 0:
            a[0] = ln_ntt((2 * EINS + s3) // 2, gesamt_stellen)
        potenz = r
        for k in range(1, N):
            vz = -1 if (k % 2 == 0) else 1
            a[k] = (vz * 2 * potenz) // k
            potenz = ntt_crt_mult_festkomma(potenz, r, gesamt_stellen)
        if key.startswith("log10"):
            ln10 = ln_ntt(10 * EINS, gesamt_stellen)
            a = [(val * EINS) // ln10 for val in a]
        return a

    if key in ("sqrt(t+2)", "sqrt(x+2)"):
        # sqrt(t+2) = ((sqrt(3)+1)/2) * (1 + r*e^(i*theta))^(1/2) * (1 + r*e^(-i*theta))^(1/2)
        s3 = isqrt_festkomma(3 * EINS, gesamt_stellen)
        r = 2 * EINS - s3
        pref = (s3 + EINS) // 2  # 1 / sqrt(2*r) = (sqrt(3) + 1) / 2

        c_bin = [EINS]
        n = 1
        while True:
            nxt = ntt_crt_mult_festkomma(c_bin[-1], r, gesamt_stellen) * (3 - 2 * n) // (2 * n)
            if nxt == 0:
                break
            c_bin.append(nxt)
            n += 1

        a = [0] * N
        for k in range(N):
            acc = 0
            for m in range(len(c_bin) - k):
                acc += ntt_crt_mult_festkomma(c_bin[m], c_bin[m + k], gesamt_stellen)
            faktor = 1 if k == 0 else 2
            a[k] = faktor * ntt_crt_mult_festkomma(pref, acc, gesamt_stellen)
        return a

    raise ValueError(f"Unbekannte Funktion für cheb_reihe_ntt: {name!r}")


def baue_cheb_dict(N: int = 16, gesamt_stellen: int | None = None) -> dict:
    """
    Erzeugt ein konsistentes Dictionary aller Standardfunktionen auf [-1, 1]
    (mit x = t + 2 bzw. x in [1, 3] für ln, log10, 1/x, sqrt).
    - gesamt_stellen=None -> float64-NumPy-Arrays (berechnet aus 40-stelligem Integer)
    - gesamt_stellen=int  -> exakte Integer-Festkommalisten
    """
    namen = [
        "sin(x)", "cos(x)", "arctan(x)",
        "exp(x)", "sinh(x)", "cosh(x)",
        "ln(t+2)", "log10(t+2)", "1/(t+2)", "sqrt(t+2)",
        "1", "x", "x^2", "x^3",
    ]
    if gesamt_stellen is not None:
        return {name: cheb_reihe_ntt(name, N, gesamt_stellen) for name in namen}

    skal = 10 ** 40
    return {
        name: np.array([v / skal for v in cheb_reihe_ntt(name, N, 40)], dtype=float)
        for name in namen
    }

#   5: NULLSTELLENSUCHE (COLLEAGUE-VARIANTEN & NTT-VERFEINERUNG)

@dataclass
class NullstellenErgebnis:
    wurzeln_reell: np.ndarray
    wurzeln_komplex: np.ndarray
    alle_eigenwerte: np.ndarray
    methode: str
    residuen: np.ndarray


def colleague_matrix(a):
    a = np.asarray(a, dtype=float)
    N = len(a) - 1
    C = np.zeros((N, N), dtype=float)
    for i in range(N - 1):                # Tridiagonale 0.5 auf den Nebendiagonalen
        C[i, i + 1] = 0.5
        C[i + 1, i] = 0.5
    C[-1, :] = -a[:-1] / (2 * a[-1])
    return C

def cheb_colleague_matrix(a_cheb: Sequence[float] | np.ndarray, tol: float = 1e-14) -> np.ndarray:
    """
    Standard-Colleague-Matrix (Tschebyscheff-Pendant zur Begleitmatrix).
    Ihre Eigenwerte sind exakt alle (reellen und komplexen) Nullstellen.
    """
    if _HAS_CYTHON:
        a_arr = np.ascontiguousarray(a_cheb, dtype=np.float64)
        if a_arr.ndim == 1 and a_arr.size > 0:
            return _cy.cheb_colleague_matrix_cy(a_arr, tol=tol, balanced=False)
    c = cheb_trim(a_cheb, tol=tol)
    n = len(c) - 1
    if n <= 0:
        return np.zeros((0, 0), dtype=float)

    C = np.zeros((n, n), dtype=float)
    if n == 1:
        C[0, 0] = -c[0] / c[1]
        return C

    C[0, 1] = 1.0
    for i in range(1, n - 1):
        C[i, i - 1] = 0.5
        C[i, i + 1] = 0.5
    C[n - 1, n - 2] = 0.5

    C[n - 1, :] -= c[:-1] / (2.0 * c[n])
    return C


def cheb_colleague_matrix_balanced(a_cheb: Sequence[float] | np.ndarray, tol: float = 1e-14) -> np.ndarray:
    """
    Symmetrisierte / gebalancte Colleague-Matrix S^{-1} C S mit
    S = diag(sqrt(2), 1, ..., 1) für bessere numerische Kondition.
    """
    if _HAS_CYTHON:
        a_arr = np.ascontiguousarray(a_cheb, dtype=np.float64)
        if a_arr.ndim == 1 and a_arr.size > 0:
            return _cy.cheb_colleague_matrix_cy(a_arr, tol=tol, balanced=True)
    C = cheb_colleague_matrix(a_cheb, tol=tol)
    if C.shape[0] <= 1:
        return C
    s2 = math.sqrt(2.0)
    C[0, :] *= 1.0 / s2
    C[:, 0] *= s2
    return C


def cheb_companion_power_matrix(a_cheb: Sequence[float] | np.ndarray, tol: float = 1e-14) -> np.ndarray:
    """
    Klassische Begleitmatrix in der Monom-Potenzbasis (über die Power-Matrix P).
    Nützlich zum direkten Genauigkeits-/Stabilitätsvergleich mit Colleague.
    """
    p = cheb_trim(cheb_zu_potenz(a_cheb), tol=tol)
    n = len(p) - 1
    if n <= 0:
        return np.zeros((0, 0), dtype=float)
    C = np.zeros((n, n), dtype=float)
    if n > 1:
        for i in range(n - 1):
            C[i + 1, i] = 1.0
    C[:, -1] = -p[:-1] / p[-1]
    return C


def _deduplicate_sorted(werte: Sequence[float], tol: float) -> np.ndarray:
    if len(werte) == 0:
        return np.array([], dtype=float)
    s = sorted(float(v) for v in werte)
    merged = [s[0]]
    for v in s[1:]:
        if abs(v - merged[-1]) <= tol:
            merged[-1] = 0.5 * (merged[-1] + v)
        else:
            merged.append(v)
    return np.array(merged, dtype=float)


_VERFEINER_METHODEN: dict[str, int] = {
    "newton": 0,
    "mod_newton": 1,
    "halley": 2,
    "householder": 3,
}


def cheb_nullstellen_verfeinern_float(
    a_cheb: Sequence[float] | np.ndarray,
    startwerte: Sequence[float],
    methode: str = "halley",
    max_iter: int = 8,
    tol: float = 1e-15,
) -> np.ndarray:
    """
    Nachverfeinerung von Nullstellen auf t in [-1, 1] mit Ableitungsmatrix D:
      - "newton"     : 2. Ordnung
      - "mod_newton" : Modifiziertes Newton u = f / f' (robust bei Doppelwurzeln!)
      - "halley"     : 3. Ordnung (D, D^2)
      - "householder": 4. Ordnung (D, D^2, D^3)
    """
    a0 = np.ascontiguousarray(a_cheb, dtype=np.float64)
    N = len(a0)
    D = cheb_ableit_matrix(N)
    a1 = D @ a0
    a2 = D @ a1
    a3 = D @ a2

    if _HAS_CYTHON:
        if methode not in _VERFEINER_METHODEN:
            raise ValueError(f"Unbekannte Verfeinerungsmethode: {methode!r}")
        sw = np.ascontiguousarray(startwerte, dtype=np.float64)
        if sw.size == 0:
            return np.array([], dtype=float)
        if a0.ndim == 1 and sw.ndim == 1 and a0.size > 0:
            return _cy.cheb_nullstellen_verfeinern_cy(
                a0, a1, a2, a3, sw,
                methode_id=_VERFEINER_METHODEN[methode],
                max_iter=max_iter,
                tol=tol,
            )

    ergebnisse = []
    for t0 in startwerte:
        t = float(t0)
        for _ in range(max_iter):
            f0 = clenshaw_eval(a0, t)
            f1 = clenshaw_eval(a1, t)
            if abs(f0) <= tol:
                break

            if methode == "newton":
                if f1 == 0.0:
                    break
                step = f0 / f1
            elif methode == "mod_newton":
                f2 = clenshaw_eval(a2, t)
                den = f1 * f1 - f0 * f2
                if den == 0.0:
                    break
                step = (f0 * f1) / den
            elif methode == "halley":
                f2 = clenshaw_eval(a2, t)
                den = 2.0 * f1 * f1 - f0 * f2
                if den == 0.0:
                    break
                step = (2.0 * f0 * f1) / den
            elif methode == "householder":
                f2 = clenshaw_eval(a2, t)
                f3 = clenshaw_eval(a3, t)
                num = 3.0 * f0 * (2.0 * f1 * f1 - f0 * f2)
                den = 6.0 * (f1 ** 3) - 6.0 * f0 * f1 * f2 + (f0 * f0) * f3
                if den == 0.0:
                    break
                step = num / den
            else:
                raise ValueError(f"Unbekannte Verfeinerungsmethode: {methode!r}")

            if abs(step) > 0.25:
                break
            t -= step
            if abs(step) <= tol * max(1.0, abs(t)):
                break
        ergebnisse.append(t)
    return np.array(ergebnisse, dtype=float)


def nullstellen_colleague(
    a_cheb: Sequence[float] | np.ndarray,
    a: float = -1.0,
    b: float = 1.0,
    methode: str = "balanced",
    imag_tol: float = 1e-7,
    rand_tol: float = 1e-9,
    merge_tol: float = 1e-9,
    nur_im_intervall: bool = True,
    verfeinern: bool = True,
    verfeiner_methode: str = "mod_newton",
    trim_tol: float = 1e-14,
) -> NullstellenErgebnis:
    """
    Findet alle reellen und komplexen Nullstellen eines Tschebyscheff-Polynoms
    auf [a, b] via Colleague-, Balanced-Colleague- oder Power-Begleitmatrix.
    """
    if methode == "colleague":
        C = cheb_colleague_matrix(a_cheb, tol=trim_tol)
    elif methode == "balanced":
        C = cheb_colleague_matrix_balanced(a_cheb, tol=trim_tol)
    elif methode == "companion_power":
        C = cheb_companion_power_matrix(a_cheb, tol=trim_tol)
    else:
        raise ValueError(f"Unbekannte Matrix-Methode: {methode!r}")

    if C.size == 0:
        leer = np.array([], dtype=float)
        return NullstellenErgebnis(leer, np.array([], dtype=complex), np.array([], dtype=complex), methode, leer)

    eig_t = np.linalg.eigvals(C)
    reell_mask = np.abs(eig_t.imag) <= imag_tol
    t_reell = eig_t[reell_mask].real
    t_komplex = eig_t[~reell_mask]

    if nur_im_intervall:
        t_reell = t_reell[(t_reell >= -1.0 - rand_tol) & (t_reell <= 1.0 + rand_tol)]
        t_reell = np.clip(t_reell, -1.0, 1.0)

    if verfeinern and len(t_reell) > 0:
        t_reell = cheb_nullstellen_verfeinern_float(a_cheb, t_reell, methode=verfeiner_methode)
        if nur_im_intervall:
            t_reell = t_reell[(t_reell >= -1.0 - rand_tol) & (t_reell <= 1.0 + rand_tol)]
            t_reell = np.clip(t_reell, -1.0, 1.0)

    t_reell = _deduplicate_sorted(t_reell, tol=merge_tol)
    x_reell = _t_zu_x(t_reell, a, b)
    x_komplex = _t_zu_x(t_komplex, a, b)
    residuen = np.array([abs(clenshaw_eval(a_cheb, float(t))) for t in t_reell], dtype=float)

    return NullstellenErgebnis(
        wurzeln_reell=x_reell,
        wurzeln_komplex=x_komplex,
        alle_eigenwerte=_t_zu_x(eig_t, a, b),
        methode=methode,
         residuen= residuen,
    )


def nullstellen_subdivision(
    f: Callable[[float], float],
    a: float,
    b: float,
    grad: int = 24,
    tol: float = 1e-13,
    max_tiefe: int = 12,
    merge_tol: float | None = None,
) -> np.ndarray:
    """
    Adaptive rekursive Colleague-Unterteilung (Chebfun-Prinzip):
    Teilt [a, b] automatisch, bis jedes Teilintervall spektral aufgelöst ist,
    und findet so auch dutzende Nullstellen auf grossen Intervallen stabil.
    """
    if merge_tol is None:
        merge_tol = 1e-9 * max(1.0, b - a)

    gefunden: list[float] = []

    def rek(xl: float, xr: float, tiefe: int) -> None:
        c = cheb_analyse(f, xl, xr, grad)
        scale = float(np.max(np.abs(c)))
        if scale == 0.0:
            return
        tail = float(np.max(np.abs(c[-3:]))) if len(c) >= 3 else 0.0
        if tail <= tol * scale or tiefe >= max_tiefe:
            erg = nullstellen_colleague(
                c, a=xl, b=xr, methode="balanced",
                imag_tol=1e-7, nur_im_intervall=True,
                verfeinern=True, verfeiner_methode="mod_newton",
            )
            gefunden.extend(erg.wurzeln_reell.tolist())
        else:
            mid = 0.5 * (xl + xr)
            rek(xl, mid, tiefe + 1)
            rek(mid, xr, tiefe + 1)

    rek(a, b, 0)
    # Gegen echte Funktion verifizieren (entfernt ggf. Nahtstellen-Artefakte)
    kandidaten = _deduplicate_sorted(gefunden, tol=merge_tol)
    return np.array(
        [x for x in kandidaten if a - 1e-9 <= x <= b + 1e-9 and abs(f(float(x))) <= 1e-5],
        dtype=float,
    )


def eigenvals_ntt_cheb(
    a_cheb: Sequence[float] | Sequence[int] | np.ndarray,
    stellen: int = 60,
    puffer: int = 20,
    ist_festkomma: bool = False,
    eingabe_stellen: int | None = None,
    methode: str = "householder",
    max_iter: int = 6,
    als_string: bool = True,
) -> list[str] | list[int]:
    """
    Hybrid-Verfahren für beliebig genaue reelle Nullstellen auf [-1, 1]:
      1) Alle Startwerte gleichzeitig via gebalancter Colleague-Matrix (~15 Stellen).
      2) Rein ganzzahlige Ableitungen a', a'', a''' via cheb_ableit_matrix_int.
      3) Verfeinerung in NTT/CRT-Festkomma per Halley (3.), Householder (4.)
         oder modifiziertem Newton (Doppelwurzeln).
    """
    gesamt = stellen + puffer
    EINS = 10 ** gesamt

    if ist_festkomma:
        if eingabe_stellen is None:
            eingabe_stellen = gesamt
        diff = gesamt - eingabe_stellen
        if diff >= 0:
            a0_int = [int(v) * (10 ** diff) for v in a_cheb]
        else:
            a0_int = [int(v) // (10 ** (-diff)) for v in a_cheb]
        a_float = np.array([int(v) / (10 ** eingabe_stellen) for v in a_cheb], dtype=float)
    else:
        a_float = np.asarray(a_cheb, dtype=float)
        a0_int = [int(round(float(v) * EINS)) for v in a_float]

    start_erg = nullstellen_colleague(
        a_float, a=-1.0, b=1.0, methode="balanced",
        nur_im_intervall=False, verfeinern=False,
    )
    reelle_startwerte = start_erg.wurzeln_reell.tolist()

    N = len(a0_int)
    D_int = cheb_ableit_matrix_int(N)
    a1_int = _matvec_int(D_int, a0_int)
    a2_int = _matvec_int(D_int, a1_int)
    a3_int = _matvec_int(D_int, a2_int) if methode == "householder" else []

    mul = lambda x, y: ntt_crt_mult_festkomma(x, y, gesamt)

    ergebnisse = []
    for t0 in reelle_startwerte:
        t = int(round(float(t0) * EINS))
        for _ in range(max_iter):
            f0 = clenshaw_eval_ntt(a0_int, t, gesamt)
            f1 = clenshaw_eval_ntt(a1_int, t, gesamt)
            if methode == "mod_newton":
                f2 = clenshaw_eval_ntt(a2_int, t, gesamt)
                zähler = mul(f0, f1)
                nenner = mul(f1, f1) - mul(f0, f2)
            elif methode == "halley":
                f2 = clenshaw_eval_ntt(a2_int, t, gesamt)
                zähler = 2 * mul(f0, f1)
                nenner = 2 * mul(f1, f1) - mul(f0, f2)
            elif methode == "householder":
                f2 = clenshaw_eval_ntt(a2_int, t, gesamt)
                f3 = clenshaw_eval_ntt(a3_int, t, gesamt)
                f1_2 = mul(f1, f1)
                f0_f2 = mul(f0, f2)
                zähler = 3 * mul(f0, 2 * f1_2 - f0_f2)
                nenner = (
                    6 * mul(f1_2, f1)
                    - 6 * mul(mul(f0, f1), f2)
                    + mul(mul(f0, f0), f3)
                )
            else:
                raise ValueError(f"Unbekannte NTT-Verfeinerung: {methode!r}")

            if nenner == 0:
                break
            step = (zähler * EINS) // nenner
            t -= step
            if abs(step) < 10 ** (puffer // 2):
                break

        if als_string:
            ergebnisse.append(format_festkomma(t, stellen, puffer))
        else:
            ergebnisse.append(t // (10 ** puffer))
    return ergebnisse

# GEWICHTSVEKTOREN T, BESTIMMTE INTEGRALE & FLÄCHENBILANZ


def cheb_integrations_matrix(N: int, quadratisch: bool = False) -> np.ndarray:
    """
    Exakte Integrationsmatrix I_mat im Tschebyscheff-Raum auf [-1, 1]:
    F(t) = int_{-1}^t f(s) ds mit F(-1) = 0.
      - quadratisch=False -> Form (N+1, N): exakt ohne Abschneiden von T_N!
      - quadratisch=True  -> Form (N, N)
    """
    if _HAS_CY_EXT and N >= 0:
        return _cy.cheb_integrations_matrix_cy(int(N), bool(quadratisch))
    rows = N if quadratisch else N + 1
    I_mat = np.zeros((rows, N), dtype=float)
    if N >= 1 and rows > 1:
        I_mat[1, 0] = 1.0
    if N >= 2 and rows > 2:
        I_mat[2, 1] = 0.25
    for k in range(2, N):
        if k + 1 < rows:
            I_mat[k + 1, k] = 1.0 / (2.0 * (k + 1))
        I_mat[k - 1, k] = -1.0 / (2.0 * (k - 1))

    # Integrationskonstante in Zeile 0 so bestimmen, dass F(-1) = 0 gilt
    for j in range(N):
        I_mat[0, j] = sum(((-1.0) ** (k + 1)) * I_mat[k, j] for k in range(1, rows))
    return I_mat


def cheb_gewichtsvektor_T(N: int) -> np.ndarray:
    """
    Spektraler Gewichtsvektor w_T für int_{-1}^1 f(t) dt = w_T @ a:
      w_T[k] = 2 / (1 - k^2)  für gerade k
      w_T[k] = 0              für ungerade k
    """
    if _HAS_CY_EXT and N >= 0:
        return _cy.cheb_gewichtsvektor_T_cy(int(N))
    w = np.zeros(N, dtype=float)
    for k in range(0, N, 2):
        w[k] = 2.0 / (1.0 - k * k)
    return w


def cheb_intervall_gewichtsvektor(t1: float, t2: float, N: int) -> np.ndarray:
    """
    Gewichtsvektor g(t1, t2) für int_{t1}^{t2} f(t) dt = g @ a direkt als Skalarprodukt.
    g = (T(t2) - T(t1))^T @ I_mat.
    """
    I_full = cheb_integrations_matrix(N, quadratisch=False)
    t_diff = cheb_eval_vektor_T(t2, N + 1) - cheb_eval_vektor_T(t1, N + 1)
    return t_diff @ I_full


def clenshaw_curtis_gewichte(N: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Clenshaw-Curtis-Quadraturgewichte w_CC und Gauss-Lobatto-Knoten
    x_j = cos(pi * j / N) im Ortsraum auf [-1, 1].
    """
    if _HAS_CY_EXT and N >= 0:
        return _cy.clenshaw_curtis_gewichte_cy(int(N))
    if N == 0:
        return np.array([2.0]), np.array([0.0])
    if N == 1:
        return np.array([1.0, 1.0]), np.array([1.0, -1.0])

    j = np.arange(N + 1)
    x = np.cos(np.pi * j / N)
    w = np.ones(N + 1, dtype=float)

    for m in range(1, (N // 2) + 1):
        coeff = 2.0 / (1.0 - 4.0 * m * m)
        if 2 * m == N:
            w += 0.5 * coeff * ((-1.0) ** j)
        else:
            w += coeff * np.cos(2.0 * np.pi * m * j / N)

    eps = np.ones(N + 1, dtype=float)
    eps[0] = 0.5
    eps[N] = 0.5
    w *= (2.0 * eps) / N
    return w, x


def cheb_integral_bestimmt(
    a_cheb: Sequence[float] | np.ndarray,
    a: float = -1.0,
    b: float = 1.0,
    x1: float | None = None,
    x2: float | None = None,
    methode: str = "gewicht",
) -> float:
    """
    Berechnet das bestimmte Integral int_{x1}^{x2} f(x) dx aus den
    Tschebyscheff-Koeffizienten von f auf [a, b].
    """
    c = np.asarray(a_cheb, dtype=float)
    skal = 0.5 * (b - a)
    if x1 is None and x2 is None:
        if methode == "gewicht":
            return float(skal * (cheb_gewichtsvektor_T(len(c)) @ c))
        elif methode == "matrix":
            F = cheb_integrations_matrix(len(c), quadratisch=False) @ c
            return float(skal * clenshaw_eval(F, 1.0))
        elif methode == "clenshaw_curtis":
            N = max(len(c) - 1, 1)
            w_cc, t_nodes = clenshaw_curtis_gewichte(N)
            f_nodes = cheb_vandermonde_matrix(t_nodes, len(c)) @ c
            return float(skal * (w_cc @ f_nodes))
        raise ValueError(f"Unbekannte Integrationsmethode: {methode!r}")

    xl = a if x1 is None else x1
    xr = b if x2 is None else x2
    tl = float(_x_zu_t(xl, a, b))
    tr = float(_x_zu_t(xr, a, b))
    g = cheb_intervall_gewichtsvektor(tl, tr, len(c))
    return float(skal * (g @ c))


def cheb_integral_ntt(a_int: Sequence[int], gesamt_stellen: int, puffer: int = 0) -> str:
    """
    Rein ganzzahlig-/rational-exaktes bestimmtes Integral auf [-1, 1]:
        int_{-1}^1 f(t) dt = sum_{k gerade} (2 * a_k) / (1 - k^2)
    """
    summe = Fraction(0)
    for k in range(0, len(a_int), 2):
        summe += Fraction(2 * int(a_int[k]), 1 - k * k)
    val_int = summe.numerator // summe.denominator
    return format_festkomma(val_int, gesamt_stellen - puffer, puffer)


@dataclass
class Flächenbilanz:
    intervall: tuple[float, float]
    nullstellen: np.ndarray
    teilintervalle: list[tuple[float, float, float, str]]
    positive_fläche: float
    negative_fläche: float
    netto_fläche: float
    gesamt_fläche: float
    direktes_integral: float
    bilanz_fehler: float


def cheb_flächenbilanz(
    a_cheb: Sequence[float] | np.ndarray,
    a: float = -1.0,
    b: float = 1.0,
    rand_tol: float = 1e-9,
    verfeiner_methode: str = "mod_newton",
    nullstellen_vorgegeben: Sequence[float] | None = None,
) -> Flächenbilanz:
    """
    Erstellt die vollständige Flächenbilanz von f(x) auf [a, b]:
      1) Bestimmt alle reellen Nullstellen in (a, b) via Colleague-Matrix
         (oder nutzt vorgegebene Nullstellen aus nullstellen_subdivision).
      2) Integriert exakt auf jedem vorzeichenkonstanten Teilintervall via I_mat.
      3) Berechnet positive, negative, Netto- und Betragsfläche sowie Bilanzfehler.
    """
    c = np.asarray(a_cheb, dtype=float)
    if nullstellen_vorgegeben is None:
        erg = nullstellen_colleague(
            c, a=a, b=b, methode="balanced",
            nur_im_intervall=True, verfeinern=True,
            verfeiner_methode=verfeiner_methode,
        )
        raw_roots = erg.wurzeln_reell
    else:
        raw_roots = np.asarray(nullstellen_vorgegeben, dtype=float)

    eps = rand_tol * max(1.0, b - a)
    innen = _deduplicate_sorted(
        [x for x in raw_roots if (a + eps) < x < (b - eps)],
        tol=eps,
    )
    grenzen = [a] + innen.tolist() + [b]

    F = cheb_integrations_matrix(len(c), quadratisch=False) @ c
    skal = 0.5 * (b - a)

    teilintervalle: list[tuple[float, float, float, str]] = []
    pos_sum = 0.0
    neg_sum = 0.0
    netto = 0.0
    gesamt = 0.0

    for xl, xr in zip(grenzen[:-1], grenzen[1:]):
        tl = float(_x_zu_t(xl, a, b))
        tr = float(_x_zu_t(xr, a, b))
        fl = float(skal * (clenshaw_eval(F, tr) - clenshaw_eval(F, tl)))
        typ = "+" if fl >= 0.0 else "-"
        teilintervalle.append((xl, xr, fl, typ))
        if fl >= 0.0:
            pos_sum += fl
        else:
            neg_sum += fl
        netto += fl
        gesamt += abs(fl)

    direkt = float(skal * (cheb_gewichtsvektor_T(len(c)) @ c))
    return Flächenbilanz(
        intervall=(a, b),
        nullstellen=innen,
        teilintervalle=teilintervalle,
        positive_fläche=pos_sum,
        negative_fläche=neg_sum,
        netto_fläche=netto,
        gesamt_fläche=gesamt,
        direktes_integral=direkt,
        bilanz_fehler=abs(netto - direkt),
    )


def cheb_flächenbilanz_funktion(
    f: Callable[[float], float],
    a: float,
    b: float,
    N: int = 32,
) -> Flächenbilanz:
    """Bequemer Wrapper: erzeugt Tschebyscheff-Approximation + Subdivision-Flächenbilanz."""
    c = cheb_analyse(f, a, b, N)
    roots = nullstellen_subdivision(f, a, b)
    return cheb_flächenbilanz(c, a=a, b=b, nullstellen_vorgegeben=roots)

#   7: DGL-SPEKTRALKOLLOKATION & DIGITALE SIGNALVERARBEITUNG (DSP)

def löse_dgl_1_ordnung(N_dgl: int = 20) -> tuple[np.ndarray, np.ndarray, float]:
    """Anfangswertproblem u'(t) + 2*u(t) = 0, u(-1) = 1 -> u(t) = exp(-2*(t+1))."""
    D_t, t_pts = cheb_kollokation_matrix(N_dgl)
    L = D_t + 2.0 * np.eye(N_dgl + 1)
    rhs = np.zeros(N_dgl + 1)
    L[-1, :] = 0.0
    L[-1, -1] = 1.0
    rhs[-1] = 1.0
    u_num = np.linalg.solve(L, rhs)
    u_exakt = np.exp(-2.0 * (t_pts + 1.0))
    return t_pts, u_num, float(np.max(np.abs(u_num - u_exakt)))


def löse_dgl_2_ordnung(N_dgl: int = 20) -> tuple[np.ndarray, np.ndarray, float]:
    """Randwertproblem u''(t) + u(t) = 0, u(-1) = 0, u(1) = 1 -> sin(t+1)/sin(2)."""
    D_t, t_pts = cheb_kollokation_matrix(N_dgl)
    L2 = (D_t @ D_t) + np.eye(N_dgl + 1)
    rhs2 = np.zeros(N_dgl + 1)
    L2[0, :] = 0.0
    L2[0, 0] = 1.0
    rhs2[0] = 1.0
    L2[-1, :] = 0.0
    L2[-1, -1] = 1.0
    rhs2[-1] = 0.0
    u_num = np.linalg.solve(L2, rhs2)
    u_exakt = np.sin(t_pts + 1.0) / np.sin(2.0)
    return t_pts, u_num, float(np.max(np.abs(u_num - u_exakt)))


def demo_dgl_und_integrale() -> None:
    print("\n" + "=" * 78)
    print("  6 & 7a: INTEGRALE, FLÄCHENBILANZ & DGL-SPEKTRALKOLLOKATION")
    print("=" * 78)

    a, b, N = 0.0, np.pi, 24
    c_sin = cheb_analyse(np.sin, a, b, N)
    i_w = cheb_integral_bestimmt(c_sin, a, b, methode="gewicht")
    i_m = cheb_integral_bestimmt(c_sin, a, b, methode="matrix")
    c_lob = cheb_analyse_lobatto(np.sin, a, b, N)
    i_cc = cheb_integral_bestimmt(c_lob, a, b, methode="clenshaw_curtis")
    print(f"Integral int_0^pi sin(x) dx | w_T: {i_w:.15f} (Err {abs(i_w - 2.0):.2e})")
    print(f"                            | I_m: {i_m:.15f} (Err {abs(i_m - 2.0):.2e})")
    print(f"                            | CC : {i_cc:.15f} (Err {abs(i_cc - 2.0):.2e})")

    # Flächenbilanz: sin(x) auf [-pi, 2*pi] -> Netto = -2.0, Gesamt = 6.0
    bil = cheb_flächenbilanz_funktion(np.sin, -np.pi, 2.0 * np.pi, N=36)
    print(f"\nFlächenbilanz sin(x) auf [-pi, 2*pi]:")
    print(f"  Nullstellen (innen) : {np.round(bil.nullstellen, 10)}")
    for xl, xr, fl, typ in bil.teilintervalle:
        print(f"  [{xl:7.4f}, {xr:7.4f}]  -> {fl:+10.6f}  ({typ})")
    print(f"  Positiv = {bil.positive_fläche:+.12f} | Negativ = {bil.negative_fläche:+.12f}")
    print(f"  Netto   = {bil.netto_fläche:+.12f} | Gesamt(|f|) = {bil.gesamt_fläche:.12f}")
    print(f"  Kontrollfehler (Netto vs. w_T @ a) = {bil.bilanz_fehler:.2e}")

    _, _, err1 = löse_dgl_1_ordnung(20)
    _, _, err2 = löse_dgl_2_ordnung(20)
    print(f"\nDGL 1. Ordnung (u' + 2u = 0)  : Max. Fehler = {err1:.2e}")
    print(f"DGL 2. Ordnung (u'' + u = 0)  : Max. Fehler = {err2:.2e}")


def demo_dsp_und_filter() -> None:
    print("\n" + "=" * 78)
    print("  7b: DIGITALE SIGNALVERARBEITUNG (DSP) & DIGITALE FILTER")
    print("=" * 78)

    signal = [10, 20, 10, 20, 100, 120, 100, 120, 10, 20, 10, 20]
    fir_kernel = [1, 2, 1]
    p, g = PRIMES[0]
    y_ntt = poly_mult_mod(signal, fir_kernel, p, g)
    y_ref = np.convolve(signal, fir_kernel).tolist()
    print(f"Exakte NTT-FIR-Faltung        : Identisch zu np.convolve? {y_ntt == y_ref}")
    print(f"Erste 8 gefilterte Samples    : {[round(v / 4.0, 2) for v in y_ntt[:8]]}")

    # Bilinear transformierter Butterworth-Tiefpass 2. Ordnung (fc=50 Hz, fs=1000 Hz)
    fs, fc = 1000.0, 50.0
    t = np.arange(0, 0.5, 1.0 / fs)
    x = np.sin(2.0 * np.pi * 20.0 * t) + 0.8 * np.sin(2.0 * np.pi * 250.0 * t)

    wc = np.tan(np.pi * fc / fs)
    k = 1.0 / (1.0 + np.sqrt(2.0) * wc + wc * wc)
    b0, b1, b2 = wc * wc * k, 2.0 * wc * wc * k, wc * wc * k
    a1 = 2.0 * (wc * wc - 1.0) * k
    a2 = (1.0 - np.sqrt(2.0) * wc + wc * wc) * k

    y = np.zeros_like(x)
    for n in range(len(x)):
        x1 = x[n - 1] if n >= 1 else 0.0
        x2 = x[n - 2] if n >= 2 else 0.0
        y1 = y[n - 1] if n >= 1 else 0.0
        y2 = y[n - 2] if n >= 2 else 0.0
        y[n] = b0 * x[n] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2

    X_mag = np.abs(np.fft.rfft(x[100:])) / (len(x[100:]) / 2)
    Y_mag = np.abs(np.fft.rfft(y[100:])) / (len(y[100:]) / 2)
    freqs = np.fft.rfftfreq(len(x[100:]), 1.0 / fs)
    idx_20 = int(np.argmin(np.abs(freqs - 20.0)))
    idx_250 = int(np.argmin(np.abs(freqs - 250.0)))
    db_atten = 20.0 * np.log10((Y_mag[idx_250] + 1e-12) / (X_mag[idx_250] + 1e-12))

    print(f"Butterworth-IIR 2. Ord (fc=50 Hz, fs=1000 Hz):")
    print(f"  20 Hz  Nutzsignal : {X_mag[idx_20]:.3f} -> {Y_mag[idx_20]:.3f}")
    print(f"  250 Hz Störung   : {X_mag[idx_250]:.3f} -> {Y_mag[idx_250]:.4f} ({db_atten:.1f} dB)")


# === Trigonometrische Funktionen (Standard-Intervall [-1, 1]) ===
a = np.array([0, 2*jv(1, 1), 0, -2*jv(3, 1), 0, 2*jv(5, 1), 0, -2*jv(7, 1)], dtype=float)  # sin(x)
a = np.array([jv(0, 1), 0, -2*jv(2, 1), 0, 2*jv(4, 1), 0, -2*jv(6, 1), 0, 2*jv(8, 1)], dtype=float)  # cos(x)
a = np.array([0, 2*jv(1, np.pi/2), 0, -2*jv(3, np.pi/2), 0, 2*jv(5, np.pi/2), 0, -2*jv(7, np.pi/2)], dtype=float)  # sin(pi/2 * x)
a = np.array([jv(0, np.pi/2), 0, -2*jv(2, np.pi/2), 0, 2*jv(4, np.pi/2), 0, -2*jv(6, np.pi/2), 0, 2*jv(8, np.pi/2)], dtype=float)  # cos(pi/2 * x)
a = np.array([0, 2*jv(1, np.pi), 0, -2*jv(3, np.pi), 0, 2*jv(5, np.pi), 0, -2*jv(7, np.pi)], dtype=float)  # sin(pi * x)
a = np.array([jv(0, np.pi), 0, -2*jv(2, np.pi), 0, 2*jv(4, np.pi), 0, -2*jv(6, np.pi), 0, 2*jv(8, np.pi)], dtype=float)  # cos(pi * x)
a = np.array([jv(0, np.pi/2), 0, -2*jv(2, np.pi/2), 0, 2*jv(4, np.pi/2), 0, -2*jv(6, np.pi/2), 0, 2*jv(8, np.pi/2)], dtype=float)  # sin(x) auf [0, pi]
a = np.array([0, -2*jv(1, np.pi/2), 0, 2*jv(3, np.pi/2), 0, -2*jv(5, np.pi/2), 0, 2*jv(7, np.pi/2)], dtype=float)  # cos(x) auf [0, pi]
a = np.array([0, 4/np.pi, 0, 4/(9*np.pi), 0, 4/(25*np.pi), 0, 4/(49*np.pi)], dtype=float)  # arcsin(x)
a = np.array([np.pi/2, -4/np.pi, 0, -4/(9*np.pi), 0, -4/(25*np.pi), 0, -4/(49*np.pi)], dtype=float)  # arccos(x)
r = np.sqrt(2) - 1
a = np.array([0, 2*r, 0, -2*r**3/3, 0, 2*r**5/5, 0, -2*r**7/7], dtype=float)  # arctan(x)
a = np.array([np.pi/2, -2*r, 0, 2*r**3/3, 0, -2*r**5/5, 0, 2*r**7/7], dtype=float)  # arccot(x)

# === Hyperbel-, Exponential- und Logarithmusfunktionen (Standard-Intervall [-1, 1]) ===
a = np.array([iv(0, 1), 2*iv(1, 1), 2*iv(2, 1), 2*iv(3, 1), 2*iv(4, 1), 2*iv(5, 1), 2*iv(6, 1)], dtype=float)  # exp(x)
a = np.array([iv(0, 1), -2*iv(1, 1), 2*iv(2, 1), -2*iv(3, 1), 2*iv(4, 1), -2*iv(5, 1), 2*iv(6, 1)], dtype=float)  # exp(-x)
a = np.array([0, 2*iv(1, 1), 0, 2*iv(3, 1), 0, 2*iv(5, 1), 0, 2*iv(7, 1)], dtype=float)  # sinh(x)
a = np.array([iv(0, 1), 0, 2*iv(2, 1), 0, 2*iv(4, 1), 0, 2*iv(6, 1), 0, 2*iv(8, 1)], dtype=float)  # cosh(x)
a = np.array([0, 2, 0, 2/3, 0, 2/5, 0, 2/7], dtype=float)  # artanh(x) auf (-1, 1)
a = np.array([-np.log(2), 2, -1, 2/3, -1/2, 2/5, -1/3], dtype=float)  # ln(1 + x) auf (-1, 1]
a = np.array([-np.log(2), -2, -1, -2/3, -1/2, -2/5, -1/3], dtype=float)  # ln(1 - x) auf [-1, 1)
a = np.array([-2*np.log(2), 0, -2, 0, -1, 0, -2/3, 0, -1/2], dtype=float)  # ln(1 - x^2) auf (-1, 1)
q = 3 - 2*np.sqrt(2)
a = np.array([2*np.log((1 + np.sqrt(2))/2), 0, 2*q, 0, -q**2, 0, 2*q**3/3, 0, -q**4/2], dtype=float)  # ln(1 + x^2)
a = np.array([-2*np.log(2), 2, -1, 2/3, -1/2, 2/5, -1/3], dtype=float)  # ln(x) auf (0, 1]

# === Wurzelfunktionen (Standard-Intervall [-1, 1]) ===
a = np.array([2/np.pi, 4/(3*np.pi), -4/(15*np.pi), 4/(35*np.pi), -4/(63*np.pi), 4/(99*np.pi), -4/(143*np.pi)], dtype=float)  # sqrt(x) auf [0, 1]
a = np.array([2*np.sqrt(2)/np.pi, 4*np.sqrt(2)/(3*np.pi), -4*np.sqrt(2)/(15*np.pi), 4*np.sqrt(2)/(35*np.pi), -4*np.sqrt(2)/(63*np.pi), 4*np.sqrt(2)/(99*np.pi)], dtype=float)  # sqrt(1 + x)
a = np.array([2*np.sqrt(2)/np.pi, -4*np.sqrt(2)/(3*np.pi), -4*np.sqrt(2)/(15*np.pi), -4*np.sqrt(2)/(35*np.pi), -4*np.sqrt(2)/(63*np.pi), -4*np.sqrt(2)/(99*np.pi)], dtype=float)  # sqrt(1 - x)
a = np.array([2/np.pi, 0, -4/(3*np.pi), 0, -4/(15*np.pi), 0, -4/(35*np.pi), 0, -4/(63*np.pi)], dtype=float)  # sqrt(1 - x^2)
a = np.array([1/np.pi, 0, -2/(3*np.pi), 0, -2/(15*np.pi), 0, -2/(35*np.pi), 0, -2/(63*np.pi)], dtype=float)  # sqrt(x * (1 - x)) auf [0, 1]
a = np.array([4/(3*np.pi), 8/(5*np.pi), 8/(35*np.pi), -8/(315*np.pi), 8/(1155*np.pi), -8/(3003*np.pi)], dtype=float)  # x^(3/2) auf [0, 1]
c0 = gamma(5/6) / (np.sqrt(np.pi) * gamma(4/3))
a = c0 * np.array([1, 1/2, -1/7, 1/14, -4/91, 11/364, -11/494], dtype=float)  # cbrt(x) auf [0, 1]
c1 = 2**(2/3) * gamma(4/3) / (gamma(5/3) * gamma(2/3))
a = c1 * np.array([0, 1, 0, -1/5, 0, 1/10, 0, -7/110, 0, 1/22], dtype=float)  # cbrt(x)
c0 = gamma(3/4) / (np.sqrt(np.pi) * gamma(5/4))
a = c0 * np.array([1, 2/5, -2/15, 14/195, -154/3315, 22/663], dtype=float)  # x^(1/4) auf [0, 1]
a = c0 * np.array([1, 0, 2/5, 0, -2/15, 0, 14/195, 0, -154/3315, 0, 22/663], dtype=float)  # sqrt(|x|)
