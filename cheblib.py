#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
cheblib.py
Eigenständige Bibliothek für exakte NTT/CRT-Festkomma-Arithmetik,
transzendente Funktionen ohne Gleitkommazahlen, Pi-Algorithmen,
Tschebyscheff-Lineare-Algebra, Power- und Toeplitz-Matrizen,
Nullstellensuche (Colleague, Subdivision, Newton, Newton-Raphson-Tschebyscheff
mit NTT, Halley, Householder), exakte Gauss-Elimination im NTT/CRT-Raum,
quadratfreie Polynomzerlegung sowie bestimmte Integrale und Flächenbilanzen.

Die gesamte Arithmetik für hohe Genauigkeiten (z. B. 1000 Nachkommastellen)
arbeitet rein ganzzahlig mit Festkomma-Skalierung (Wert * 10**stellen).
Über die globale Variable AUSGABE = True (oder den Funktionsparameter
ausgabe=True/False) lassen sich sämtliche Zwischenschritte, Koeffizienten,
Toeplitz-plus-Hankel-Matrizen, Power-Matrizen und Lösungswege wie von Hand
nachvollziehbar ausgeben.
'''
from __future__ import annotations
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal, getcontext
from fractions import Fraction
import importlib
import math
import os
import sys
from typing import TYPE_CHECKING, Any, overload
import numpy as np

if hasattr(sys, "set_int_max_str_digits"): # präzision stellen licht auf 4300 limitieren (standartmässig)
    sys.set_int_max_str_digits(0)

# Globale Steuerung für ausführliche Schritt-für-Schritt-Ausgaben.
# Wenn eine Funktion mit ausgabe=None aufgerufen wird, gilt dieser Wert.
AUSGABE: bool = True
STELLEN: int = 60
PUFFER: int = 24
stellen = STELLEN  # Alias für bequemen Zugriff über ch.stellen = 6000


def _ensure_str_digits(anzahl: int) -> None:
    '''Erhöht sys.set_int_max_str_digits automatisch, falls mehr als 4300 Ziffern nötig sind.'''
    if not hasattr(sys, "get_int_max_str_digits"):
        return
    aktuell = sys.get_int_max_str_digits()
    if aktuell != 0 and anzahl > aktuell:
        sys.set_int_max_str_digits(anzahl + 1024)


def _eff_stellen(wert: int | None) -> int:
    '''Ermittelt die effektive Stellenzahl aus Parameter oder globaler Variable STELLEN/stellen.'''
    if wert is not None:
        return int(wert)
    return int(stellen if stellen != STELLEN else STELLEN)


def _eff_puffer(wert: int | None) -> int:
    '''Ermittelt den effektiven Schutzpuffer aus Parameter oder globaler Variable PUFFER.'''
    return PUFFER if wert is None else int(wert)

_UINT64_LIMIT = 1 << 64

_CY_BASE_REQUIRED = (
    "poly_mult_mod",
    "ntt_crt_mult_festkomma_cy",
    "clenshaw_eval_cy",
    "cheb_colleague_matrix_cy",
    "cheb_nullstellen_verfeinern_cy",
)

_CY_EXT_REQUIRED = (
    "ntt_cy",
    "bbp_s_cy",
    "cheb_trim_cy",
    "cheb_mul_cy",
    "cheb_eval_vektor_T_cy",
    "cheb_vandermonde_matrix_cy",
    "cheb_zu_potenz_matrix_cy",
    "potenz_zu_cheb_matrix_cy",
    "cheb_ableit_matrix_cy",
    "cheb_mult_matrix_cy",
    "cheb_kollokation_matrix_cy",
    "cheb_integrations_matrix_cy",
    "cheb_gewichtsvektor_T_cy",
    "clenshaw_curtis_gewichte_cy",
)


def _has_attrs(obj: Any, names: Sequence[str]) -> bool:
    '''Prüft, ob ein geladenes Modul alle erwarteten Funktionsnamen bereitstellt.'''
    return all(hasattr(obj, name) for name in names)


_DISABLE_CYTHON = os.environ.get("CHEB_NO_CYTHON", "").strip().lower() in (
    "1",
    "true",
    "yes",
)

_cy: Any
_HAS_CYTHON: bool
_HAS_CY_EXT: bool

if TYPE_CHECKING or _DISABLE_CYTHON:
    _cy = None
    _HAS_CYTHON = False
    _HAS_CY_EXT = False
else:
    try:
        _cy = importlib.import_module("cheb")
    except ImportError:
        _cy = None
        _HAS_CYTHON = False
        _HAS_CY_EXT = False
    else:
        _HAS_CYTHON = _has_attrs(_cy, _CY_BASE_REQUIRED)
        _HAS_CY_EXT = _HAS_CYTHON and _has_attrs(_cy, _CY_EXT_REQUIRED)


def _zeige(ausgabe: bool | None) -> bool:
    '''Ermittelt effektiv, ob Zwischenschritte gedruckt werden sollen.'''
    return AUSGABE if ausgabe is None else bool(ausgabe)


def _trunc_div(num: int, den: int) -> int:
    '''
    Exakte Ganzzahldivision mit Rundung gegen 0 (setzt den > 0 voraus).
    Im Unterschied zu Python's // (Floor-Division gegen -Unendlich) bleibt das
    Vorzeichen symmetrisch, was bei abwechselnden Reihen-Termen entscheidend ist.
    '''
    if den <= 0:
        raise ValueError("Nenner muss positiv sein.")
    return -(abs(num) // den) if num < 0 else (num // den)


def _drucke_matrix(name: str, M: Sequence[Sequence[Any]] | np.ndarray, stellen: int = 6) -> None:
    '''Druckt eine Matrix übersichtlich und ausgerichtet zur Hand-Nachvollziehbarkeit.'''
    print(f"  Matrix {name}:")
    arr = np.asarray(M)
    if arr.size == 0:
        print("    (leer)")
        return
    if arr.dtype == object or np.issubdtype(arr.dtype, np.integer):
        for i in range(arr.shape[0]):
            zeile = "  ".join(f"{str(arr[i, j]):>8s}" for j in range(arr.shape[1]))
            print(f"    [ {zeile} ]")
    else:
        for i in range(arr.shape[0]):
            zeile = "  ".join(f"{float(arr[i, j]):>{stellen + 5}.{stellen}f}" for j in range(arr.shape[1]))
            print(f"    [ {zeile} ]")


def _drucke_vektor(name: str, v: Sequence[Any] | np.ndarray, stellen: int = 8) -> None:
    '''Druckt einen Koeffizienten- oder Ergebnisvektor sauber formatiert.'''
    arr = np.asarray(v)
    if arr.size == 0:
        print(f"  {name} = []")
        return
    if arr.dtype == object or np.issubdtype(arr.dtype, np.integer):
        eintraege = ", ".join(str(x) for x in arr.tolist())
    else:
        eintraege = ", ".join(f"{float(x):.{stellen}g}" for x in arr.tolist())
    print(f"  {name} = [{eintraege}]")


# Abschnitt 1: Exakte NTT/CRT-Festkomma-Arithmetik

PRIMES: list[tuple[int, int]] = [
    (998244353, 3),
    (1004535809, 3),
    (469762049, 3),
]

_CRT_MODULE = [p for p, _ in PRIMES]
_CRT_M = math.prod(_CRT_MODULE)
_CRT_BASIS = [(_CRT_M // m_i) * pow(_CRT_M // m_i, -1, m_i) for m_i in _CRT_MODULE]


def _ist_uint64_seq(seq: Sequence[int]) -> bool:
    if isinstance(seq, np.ndarray):
        return seq.ndim == 1 and seq.dtype == np.uint64
    return all(
        isinstance(x, (int, np.integer))
        and not isinstance(x, bool)
        and 0 <= int(x) < _UINT64_LIMIT
        for x in seq
    )


def ntt(
    a: Sequence[int],
    mod: int,
    g: int,
    invert: bool = False,
    ausgabe: bool | None = None,
) -> list[int]:
    '''Iterative Cooley-Tukey Number Theoretic Transform (NTT) im endlichen Körper F_mod.'''
    if mod <= 0:
        raise ValueError(f"Modulo muss positiv sein, erhalten: {mod}")
    n = len(a)
    if n == 0:
        return []
    if n > 1 and (n & (n - 1)) != 0:
        raise ValueError(f"Länge von a muss eine Zweierpotenz sein, erhalten: {n}")

    zeige = _zeige(ausgabe)
    if (
        not zeige
        and _HAS_CY_EXT
        and n > 1
        and mod < (1 << 32)
        and 0 <= g < _UINT64_LIMIT
        and _ist_uint64_seq(a)
    ):
        return list(_cy.ntt_cy(a, int(mod), int(g), bool(invert)))

    out = [int(x) % mod for x in a]
    if n == 1:
        return out

    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            out[i], out[j] = out[j], out[i]

    if zeige:
        richtung = "invers" if invert else "vorwärts"
        print(f"[ntt] Start ({richtung}), n={n}, mod={mod}, g={g}")
        print(f"  Nach Bit-Reversal: {out[:16]}{' ...' if n > 16 else ''}")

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
        if zeige:
            print(f"  Butterfly-Blocklänge {length:4d} (w_len={w_len}): {out[:16]}{' ...' if n > 16 else ''}")
        length <<= 1

    return out


def ntt_rekursiv(
    a: Sequence[int],
    mod: int,
    g: int,
    invert: bool = False,
    ausgabe: bool | None = None,
) -> list[int]:
    '''Rekursive Cooley-Tukey-NTT als didaktische Referenz.'''
    n = len(a)
    if n <= 1:
        return [int(x) % mod for x in a]
    if (n & (n - 1)) != 0:
        raise ValueError(f"Länge von a muss eine Zweierpotenz sein, erhalten: {n}")

    gerade = ntt_rekursiv(a[0::2], mod, g, invert, ausgabe=False)
    ungerade = ntt_rekursiv(a[1::2], mod, g, invert, ausgabe=False)

    w_step = pow(g, (mod - 1) // n, mod)
    if invert:
        w_step = pow(w_step, mod - 2, mod)

    w = 1
    res = [0] * n
    for k in range(n // 2):
        t = (w * ungerade[k]) % mod
        res[k] = (gerade[k] + t) % mod
        res[k + n // 2] = (gerade[k] - t) % mod
        w = (w * w_step) % mod

    if _zeige(ausgabe):
        print(f"[ntt_rekursiv] n={n}, mod={mod}, invert={invert} -> {res[:16]}{' ...' if n > 16 else ''}")
    return res


def poly_mult_mod(
    a: Sequence[int],
    b: Sequence[int],
    mod: int,
    g: int,
    ausgabe: bool | None = None,
) -> list[int]:
    '''Multipliziert zwei ganzzahlige Polynome exakt modulo mod über den Faltungssatz der NTT.'''
    if mod <= 0:
        raise ValueError(f"Modulo muss positiv sein, erhalten: {mod}")
    if len(a) == 0 or len(b) == 0:
        return []

    zeige = _zeige(ausgabe)
    if (
        not zeige
        and _HAS_CYTHON
        and mod < (1 << 32)
        and 0 <= g < _UINT64_LIMIT
        and _ist_uint64_seq(a)
        and _ist_uint64_seq(b)
    ):
        return list(_cy.poly_mult_mod(a, b, int(mod), int(g)))

    target = len(a) + len(b) - 1
    n = 1
    while n < target:
        n <<= 1

    fa = ntt(list(a) + [0] * (n - len(a)), mod, g, ausgabe=False)
    fb = ntt(list(b) + [0] * (n - len(b)), mod, g, ausgabe=False)
    fc = [(fa[i] * fb[i]) % mod for i in range(n)]
    c = ntt(fc, mod, g, invert=True, ausgabe=False)
    inv_n = pow(n, mod - 2, mod)
    ergebnis = [(x * inv_n) % mod for x in c[:target]]

    if zeige:
        print(f"[poly_mult_mod] mod={mod}, target={target}, n={n}, inv_n={inv_n}")
        print(f"  a = {list(a)[:12]}{' ...' if len(a) > 12 else ''}")
        print(f"  b = {list(b)[:12]}{' ...' if len(b) > 12 else ''}")
        print(f"  c = {ergebnis[:12]}{' ...' if len(ergebnis) > 12 else ''}")
    return ergebnis


def crt(
    reste: Sequence[int],
    module: Sequence[int] | None = None,
    ausgabe: bool | None = None,
) -> int:
    '''Chinesischer Restsatz (CRT) zur exakten Rekonstruktion einer ganzen Zahl.'''
    if module is None or list(module) == _CRT_MODULE:
        summe = 0
        for r_i, basis_i in zip(reste, _CRT_BASIS, strict=True):
            summe = (summe + int(r_i) * basis_i) % _CRT_M
        if _zeige(ausgabe):
            print(f"[crt] Standardmodule {_CRT_MODULE}, Reste={list(reste)} -> {summe}")
        return summe

    if len(module) == 0:
        raise ValueError("module darf nicht leer sein.")
    M = math.prod(module)
    summe = 0
    for r_i, m_i in zip(reste, module, strict=True):
        M_i = M // m_i
        summe = (summe + r_i * M_i * pow(M_i, -1, m_i)) % M
    if _zeige(ausgabe):
        print(f"[crt] Module={list(module)}, Reste={list(reste)} -> {summe}")
    return summe


def ntt_crt_mult_festkomma(
    x_int: int,
    y_int: int,
    stellen: int,
    ausgabe: bool | None = None,
) -> int:
    '''Multipliziert zwei Festkommazahlen (Wert * 10**stellen) exakt über NTT + CRT.'''
    if stellen < 0:
        raise ValueError("stellen darf nicht negativ sein.")
    if x_int == 0 or y_int == 0:
        return 0

    zeige = _zeige(ausgabe)
    if not zeige and _HAS_CYTHON:
        return int(_cy.ntt_crt_mult_festkomma_cy(int(x_int), int(y_int), int(stellen)))

    def zu_vektor(val: int) -> list[int]:
        v: list[int] = []
        while val > 0:
            v.append(val % 1000)
            val //= 1000
        return v

    a = zu_vektor(abs(x_int))
    b = zu_vektor(abs(y_int))

    felder = [poly_mult_mod(a, b, p, g, ausgabe=False) for p, g in PRIMES]
    laenge = len(felder[0])
    gefaltet = [crt([feld[i] for feld in felder], ausgabe=False) for i in range(laenge)]

    ergebnis = 0
    basis_potenz = 1
    uebertrag = 0
    for wert in gefaltet:
        gesamt = wert + uebertrag
        ergebnis += (gesamt % 1000) * basis_potenz
        uebertrag = gesamt // 1000
        basis_potenz *= 1000
    ergebnis += uebertrag * basis_potenz

    vorzeichen = -1 if (x_int < 0) ^ (y_int < 0) else 1
    res = vorzeichen * (ergebnis // (10**stellen))

    if zeige:
        print(f"[ntt_crt_mult_festkomma] stellen={stellen}, Blöcke a={len(a)}, b={len(b)}, Faltungslänge={laenge}")
        print(f"  Ergebnis (gekürzt): {format_festkomma(res, stellen)[:40]}...")
    return res


def ntt_crt_pow_festkomma(
    x_int: int,
    exp: int,
    stellen: int,
    ausgabe: bool | None = None,
) -> int:
    '''Berechnet x**exp in O(log |exp|) Multiplikationen via binärer Exponentiation und NTT/CRT.'''
    if stellen < 0:
        raise ValueError("stellen darf nicht negativ sein.")
    EINS = 10**stellen
    if exp == 0:
        return EINS
    if exp == 1:
        return x_int
    if exp < 0:
        pos = ntt_crt_pow_festkomma(x_int, -exp, stellen, ausgabe=False)
        return _trunc_div(EINS * EINS, pos)

    zeige = _zeige(ausgabe)
    ergebnis = EINS
    basis = x_int
    e_rest = exp
    schritt = 0
    while e_rest > 0:
        schritt += 1
        if e_rest & 1:
            ergebnis = ntt_crt_mult_festkomma(ergebnis, basis, stellen, ausgabe=False)
        if zeige:
            print(f"  [pow Schritt {schritt}] exp_bit={e_rest & 1}, rest={e_rest >> 1}")
        e_rest >>= 1
        if e_rest > 0:
            basis = ntt_crt_mult_festkomma(basis, basis, stellen, ausgabe=False)
    return ergebnis


def zu_festkomma(wert: int | float | str | np.number, gesamt_stellen: int) -> int:
    '''Wandelt int, float, NumPy-Skalare oder Dezimal-Strings verlustfrei in Festkomma um.'''
    if gesamt_stellen < 0:
        raise ValueError("gesamt_stellen darf nicht negativ sein.")
    EINS = 10**gesamt_stellen
    if isinstance(wert, int) and not isinstance(wert, bool):
        return wert * EINS
    s = str(wert).strip().lower()
    if not s:
        raise ValueError("Leerer String kann nicht in Festkomma umgewandelt werden.")
    vz = -1 if s.startswith("-") else 1
    if s[0] in "+-":
        s = s[1:]
    if "e" in s:
        mantisse, exp_str = s.split("e")
        exp = int(exp_str)
    else:
        mantisse, exp = s, 0
    ganz, nachkomma = mantisse.split(".") if "." in mantisse else (mantisse, "")
    ziffern = ganz + nachkomma
    shift = gesamt_stellen - len(nachkomma) + exp
    if shift >= 0:
        return vz * int(ziffern) * (10**shift)
    return vz * (int(ziffern) // (10 ** (-shift)))


def isqrt_festkomma(a_int: int, stellen: int) -> int:
    '''Exakte Festkomma-Quadratwurzel sqrt(a) ohne float.'''
    if stellen < 0:
        raise ValueError("stellen darf nicht negativ sein.")
    if a_int < 0:
        raise ValueError("Wurzel aus negativer Zahl ist nicht reell.")
    if a_int == 0:
        return 0
    return math.isqrt(a_int * (10**stellen))


def format_festkomma(val_int: int, stellen: int | None = None, puffer: int = 0) -> str:
    '''Schneidet den internen Schutzpuffer ab und formatiert als Dezimal-String.'''
    st = _eff_stellen(stellen)
    if st < 0 or puffer < 0:
        raise ValueError("stellen und puffer dürfen nicht negativ sein.")
    val = abs(val_int) // (10**puffer)
    vz = "-" if val_int < 0 and val != 0 else ""
    _ensure_str_digits(st + 64)
    if st == 0:
        return vz + str(val)
    s = str(val).zfill(st + 1)
    return vz + s[:-st] + "." + s[-st:]


# Abschnitt 2: Transzendente Funktionen in reinem Integer-Festkomma

def sin_cos_ntt(
    x_int: int,
    gesamt_stellen: int,
    ausgabe: bool | None = None,
) -> tuple[int, int]:
    '''Berechnet (sin(x), cos(x)) im exakten Integer-Festkommaformat ohne float.'''
    if gesamt_stellen < 0:
        raise ValueError("gesamt_stellen darf nicht negativ sein.")
    eins_out = 10**gesamt_stellen
    if x_int == 0:
        return 0, eins_out

    negativ = x_int < 0
    abs_x = abs(x_int)

    k = 0
    while (abs_x * 100) > (eins_out << k):
        k += 1

    puffer = 24 + k
    intern = gesamt_stellen + puffer
    skal = 10**puffer
    EINS = 10**intern
    r = (abs_x * skal) >> k

    r2 = ntt_crt_mult_festkomma(r, r, intern, ausgabe=False)
    cos_v, term_c = EINS, EINS
    sin_v, term_s = r, r
    m = 1

    while term_c != 0 or term_s != 0:
        if term_c != 0:
            term_c = _trunc_div(
                -ntt_crt_mult_festkomma(term_c, r2, intern, ausgabe=False),
                (2 * m - 1) * (2 * m),
            )
            cos_v += term_c
        if term_s != 0:
            term_s = _trunc_div(
                -ntt_crt_mult_festkomma(term_s, r2, intern, ausgabe=False),
                (2 * m) * (2 * m + 1),
            )
            sin_v += term_s
        m += 1

    for _ in range(k):
        cos_neu = (
            ntt_crt_mult_festkomma(cos_v, cos_v, intern, ausgabe=False)
            - ntt_crt_mult_festkomma(sin_v, sin_v, intern, ausgabe=False)
        )
        sin_neu = 2 * ntt_crt_mult_festkomma(sin_v, cos_v, intern, ausgabe=False)
        cos_v, sin_v = cos_neu, sin_neu

    sin_out = _trunc_div(sin_v, skal)
    cos_out = _trunc_div(cos_v, skal)
    if _zeige(ausgabe):
        print(f"[sin_cos_ntt] Halbierungen k={k}, Taylor-Terme m={m - 1}, intern={intern} Stellen")
    return (-sin_out if negativ else sin_out), cos_out


def sin_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    return sin_cos_ntt(x_int, gesamt_stellen, ausgabe=ausgabe)[0]


def cos_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    return sin_cos_ntt(x_int, gesamt_stellen, ausgabe=ausgabe)[1]


def tan_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    s, c = sin_cos_ntt(x_int, gesamt_stellen, ausgabe=ausgabe)
    if c == 0:
        raise ZeroDivisionError("tan(x) hat hier eine Polstelle (cos(x) == 0).")
    num = s * (10**gesamt_stellen)
    if c < 0:
        num, c = -num, -c
    return _trunc_div(num, c)


def exp_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    if gesamt_stellen < 0:
        raise ValueError("gesamt_stellen darf nicht negativ sein.")
    eins_out = 10**gesamt_stellen
    if x_int == 0:
        return eins_out

    negativ = x_int < 0
    abs_x = abs(x_int)

    k = 0
    while (abs_x * 100) > (eins_out << k):
        k += 1

    puffer = 24 + k
    intern = gesamt_stellen + puffer
    skal = 10**puffer
    EINS = 10**intern
    r = (abs_x * skal) >> k

    summe = EINS
    term = EINS
    m = 1
    while term != 0:
        term = ntt_crt_mult_festkomma(term, r, intern, ausgabe=False) // m
        summe += term
        m += 1

    for _ in range(k):
        summe = ntt_crt_mult_festkomma(summe, summe, intern, ausgabe=False)

    if negativ:
        summe = (EINS * EINS) // summe
    if _zeige(ausgabe):
        print(f"[exp_ntt] Halbierungen k={k}, Taylor-Terme m={m - 1}, intern={intern} Stellen")
    return summe // skal


def sinh_cosh_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> tuple[int, int]:
    if gesamt_stellen < 0:
        raise ValueError("gesamt_stellen darf nicht negativ sein.")
    if x_int == 0:
        return 0, 10**gesamt_stellen
    puffer = 12
    intern = gesamt_stellen + puffer
    skal = 10**puffer
    EINS = 10**intern
    e_pos = exp_ntt(abs(x_int) * skal, intern, ausgabe=ausgabe)
    e_neg = (EINS * EINS) // e_pos
    s = ((e_pos - e_neg) // 2) // skal
    c = ((e_pos + e_neg) // 2) // skal
    return (-s if x_int < 0 else s), c


def artanh_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    if gesamt_stellen < 0:
        raise ValueError("gesamt_stellen darf nicht negativ sein.")
    if x_int == 0:
        return 0
    eins_out = 10**gesamt_stellen
    if abs(x_int) >= eins_out:
        raise ValueError("artanh(x) ist reell nur für |x| < 1 definiert.")
    puffer = 24
    intern = gesamt_stellen + puffer
    skal = 10**puffer
    EINS = 10**intern
    negativ = x_int < 0
    r = abs(x_int) * skal
    k = 0
    while r > EINS // 50:
        r2 = ntt_crt_mult_festkomma(r, r, intern, ausgabe=False)
        wurzel = isqrt_festkomma(EINS - r2, intern)
        r = (r * EINS) // (EINS + wurzel)
        k += 1
    r2 = ntt_crt_mult_festkomma(r, r, intern, ausgabe=False)
    summe = r
    potenz = r
    m = 1
    while True:
        potenz = ntt_crt_mult_festkomma(potenz, r2, intern, ausgabe=False)
        term = potenz // (2 * m + 1)
        if term == 0:
            break
        summe += term
        m += 1
    res = (summe << k) // skal
    if _zeige(ausgabe):
        print(f"[artanh_ntt] Halbierungen k={k}, Taylor-Terme m={m}, intern={intern} Stellen")
    return -res if negativ else res


def ln_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    if gesamt_stellen < 0:
        raise ValueError("gesamt_stellen darf nicht negativ sein.")
    if x_int <= 0:
        raise ValueError("ln(x) ist reell nur für x > 0 definiert.")
    if x_int == 10**gesamt_stellen:
        return 0
    puffer = 24
    intern = gesamt_stellen + puffer
    skal = 10**puffer
    EINS = 10**intern
    r = x_int * skal
    k = 0
    if r > 2 * EINS:
        while (r >> k) > 2 * EINS:
            k += 1
        r = r >> k
    elif r < EINS // 2:
        while (r << (-k)) < EINS // 2:
            k -= 1
        r = r << (-k)
    y = _trunc_div((r - EINS) * EINS, r + EINS)
    res = 2 * artanh_ntt(y, intern, ausgabe=False)
    if k != 0:
        ln2 = 2 * artanh_ntt(EINS // 3, intern, ausgabe=False)
        res += k * ln2
    if _zeige(ausgabe):
        print(f"[ln_ntt] Zweierpotenz-Shift k={k}, intern={intern} Stellen")
    return _trunc_div(res, skal)


def log_ntt(x_int: int, basis_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    ln_b = ln_ntt(basis_int, gesamt_stellen, ausgabe=ausgabe)
    if ln_b == 0:
        raise ValueError("Logarithmusbasis darf nicht 1 sein.")
    num = ln_ntt(x_int, gesamt_stellen, ausgabe=ausgabe) * (10**gesamt_stellen)
    if ln_b < 0:
        num, ln_b = -num, -ln_b
    return _trunc_div(num, ln_b)


def log10_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    return log_ntt(x_int, 10 * (10**gesamt_stellen), gesamt_stellen, ausgabe=ausgabe)


def pow_reell_ntt(x_int: int, alpha_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    '''Berechnet x**alpha für beliebige reelle Exponenten alpha über exp(alpha * ln(x)).'''
    EINS = 10**gesamt_stellen
    if alpha_int == 0:
        return EINS
    if x_int <= 0:
        raise ValueError("pow_reell_ntt benötigt x > 0.")
    ln_x = ln_ntt(x_int, gesamt_stellen, ausgabe=False)
    prod = ntt_crt_mult_festkomma(alpha_int, ln_x, gesamt_stellen, ausgabe=False)
    res = exp_ntt(prod, gesamt_stellen, ausgabe=False)
    if _zeige(ausgabe):
        print(f"[pow_reell_ntt] x^alpha berechnet mit {gesamt_stellen} Stellen.")
    return res


# Abschnitt 3: Pi-Berechnung (komplett ohne Pi als Eingabe)

def pi_newton_sin_ntt(stellen: int | None = None, puffer: int | None = None, ausgabe: bool | None = None) -> tuple[str, int]:
    stellen = _eff_stellen(stellen)
    puffer = _eff_puffer(puffer)
    gesamt = stellen + puffer
    EINS = 10**gesamt
    x = 3 * EINS
    zeige = _zeige(ausgabe)
    if zeige:
        print(f"[pi_newton_sin_ntt] Ziel: {stellen} Stellen (puffer={puffer}), Start x0 = 3")
    iterationen = 0
    for i in range(1, 20):
        iterationen = i
        s, c = sin_cos_ntt(x, gesamt, ausgabe=False)
        num = s * EINS
        if c < 0:
            num, c = -num, -c
        step = _trunc_div(num, c)
        x -= step
        if zeige:
            genau = max(0, gesamt - len(str(abs(step)))) if step != 0 else stellen
            print(f"  Iteration {i:2d}: ca. {min(stellen, genau):4d} Stellen")
        if abs(step) < 10 ** (puffer // 2):
            break
    return format_festkomma(x, stellen, puffer), iterationen


def pi_ramanujan_ntt(stellen: int | None = None, puffer: int | None = None, ausgabe: bool | None = None) -> tuple[str, int]:
    stellen = _eff_stellen(stellen)
    puffer = _eff_puffer(puffer)
    gesamt = stellen + puffer
    EINS = 10**gesamt
    sqrt2 = isqrt_festkomma(2 * EINS, gesamt)
    zeige = _zeige(ausgabe)
    summe = 0
    k = 0
    fak4k = 1
    fakk = 1
    pow396 = 1
    while True:
        term = (fak4k * (1103 + 26390 * k) * EINS) // ((fakk**4) * pow396)
        if term == 0:
            break
        summe += term
        k += 1
        for m in range(4 * (k - 1) + 1, 4 * k + 1):
            fak4k *= m
        fakk *= k
        pow396 *= 396**4
    inv_pi = (2 * ntt_crt_mult_festkomma(sqrt2, summe, gesamt, ausgabe=False)) // 9801
    pi_val = (EINS * EINS) // inv_pi
    if zeige:
        print(f"[pi_ramanujan_ntt] Fertig nach {k} Termen.")
    return format_festkomma(pi_val, stellen, puffer), k


def pi_chudnovsky_ntt(stellen: int | None = None, puffer: int | None = None, ausgabe: bool | None = None) -> tuple[str, int]:
    stellen = _eff_stellen(stellen)
    puffer = _eff_puffer(puffer)
    gesamt = stellen + puffer
    EINS = 10**gesamt
    sqrt_10005 = isqrt_festkomma(10005 * EINS, gesamt)
    zeige = _zeige(ausgabe)
    summe = 0
    k = 0
    fak6k = 1
    fak3k = 1
    fakk = 1
    pow_c3 = 1
    c3 = 640320**3
    while True:
        vz = -1 if (k & 1) else 1
        zaehler = vz * fak6k * (545140134 * k + 13591409)
        nenner = fak3k * (fakk**3) * pow_c3
        term = _trunc_div(zaehler * EINS, nenner)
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
    if zeige:
        print(f"[pi_chudnovsky_ntt] Fertig nach {k} Termen.")
    return format_festkomma(pi_val, stellen, puffer), k


def bbp_hex_digit_pi(n: int, anzahl: int = 8, ausgabe: bool | None = None) -> str:
    if n < 0 or anzahl < 0:
        raise ValueError("n und anzahl dürfen nicht negativ sein.")
    def s(j: int, d: int) -> float:
        if _HAS_CY_EXT and (8 * d + j) < (1 << 32):
            return float(_cy.bbp_s_cy(int(j), int(d)))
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
    val = 4.0 * s(1, n) - 2.0 * s(4, n) - s(5, n) - s(6, n)
    val -= math.floor(val)
    if val >= 1.0 or val < 0.0:
        val = 0.0
    hex_chars = "0123456789ABCDEF"
    out: list[str] = []
    for _ in range(anzahl):
        val *= 16.0
        digit = min(max(int(val), 0), 15)
        out.append(hex_chars[digit])
        val -= digit
    erg = "".join(out)
    if _zeige(ausgabe):
        print(f"[bbp_hex_digit_pi] Position n={n}, anzahl={anzahl} -> {erg}")
    return erg


# Abschnitt 4: Tschebyscheff-Algebra, Power- und Toeplitz-Matrizen & exakte Reihen

@overload
def _t_zu_x(t: float, a: float, b: float) -> float: ...
@overload
def _t_zu_x(t: np.ndarray, a: float, b: float) -> np.ndarray: ...
def _t_zu_x(t: np.ndarray | float, a: float, b: float) -> np.ndarray | float:
    return 0.5 * (a + b) + 0.5 * (b - a) * t

@overload
def _x_zu_t(x: float, a: float, b: float) -> float: ...
@overload
def _x_zu_t(x: np.ndarray, a: float, b: float) -> np.ndarray: ...
def _x_zu_t(x: np.ndarray | float, a: float, b: float) -> np.ndarray | float:
    if b == a:
        raise ValueError("Intervallgrenzen a und b dürfen nicht gleich sein.")
    return (2.0 * x - (a + b)) / (b - a)


def cheb_analyse(f: Callable[[float], float], a: float, b: float, N: int, ausgabe: bool | None = None) -> np.ndarray:
    k = np.arange(N)
    theta = np.pi * (2 * k + 1) / (2 * N)
    x_k = _t_zu_x(np.cos(theta), a, b)
    f_vals = np.array([f(float(x)) for x in x_k], dtype=float)
    n = np.arange(N)[:, None]
    C = (2.0 / N) * np.cos(n * theta[None, :])
    C[0, :] *= 0.5
    coeffs = C @ f_vals
    if _zeige(ausgabe):
        print(f"[cheb_analyse] Intervall [{a}, {b}], N={N}")
        _drucke_vektor("Koeffizienten a", coeffs)
    return coeffs


def clenshaw_eval(a_cheb: Sequence[float] | np.ndarray, t: float | complex) -> float | complex:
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
        and not isinstance(t, bool)
    ):
        return float(_cy.clenshaw_eval_cy(a_cheb, float(t)))
    is_complex = isinstance(t, complex)
    d_next: float | complex = 0.0
    d_next2: float | complex = 0.0
    for k in range(n - 1, 0, -1):
        d_curr = a_cheb[k] + 2.0 * t * d_next - d_next2
        d_next2 = d_next
        d_next = d_curr
    res = a_cheb[0] + t * d_next - d_next2
    return complex(res) if is_complex else float(res)


def clenshaw_eval_ntt(a_int: Sequence[int], t_int: int, gesamt_stellen: int) -> int:
    if not a_int:
        return 0
    d_next = 0
    d_next2 = 0
    for k in range(len(a_int) - 1, 0, -1):
        td = ntt_crt_mult_festkomma(t_int, d_next, gesamt_stellen, ausgabe=False)
        d_curr = a_int[k] + 2 * td - d_next2
        d_next2 = d_next
        d_next = d_curr
    return a_int[0] + ntt_crt_mult_festkomma(t_int, d_next, gesamt_stellen, ausgabe=False) - d_next2


def cheb_trim(a_cheb: Sequence[float] | np.ndarray, tol: float = 1e-14) -> np.ndarray:
    if _HAS_CY_EXT:
        c_arr = np.ascontiguousarray(a_cheb, dtype=np.float64)
        if c_arr.ndim == 1:
            return np.asarray(_cy.cheb_trim_cy(c_arr, float(tol)), dtype=float)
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
    return c[: idx + 1].copy()


def cheb_zu_potenz_matrix(N: int, exakt_int: bool = False, ausgabe: bool | None = None) -> np.ndarray:
    zeige = _zeige(ausgabe)
    if not zeige and _HAS_CY_EXT and not exakt_int:
        return np.asarray(_cy.cheb_zu_potenz_matrix_cy(int(N)), dtype=float)
    dtype: Any = object if exakt_int else float
    P = np.zeros((N, N), dtype=dtype)
    zero: int | float = 0 if exakt_int else 0.0
    one: int | float = 1 if exakt_int else 1.0
    two: int | float = 2 if exakt_int else 2.0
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
    if zeige:
        _drucke_matrix("Power-Matrix P (Tschebyscheff -> Monom)", P)
    return P


def potenz_zu_cheb_matrix(N: int, exakte_brueche: bool = False, ausgabe: bool | None = None) -> np.ndarray:
    zeige = _zeige(ausgabe)
    if not zeige and _HAS_CY_EXT and not exakte_brueche:
        return np.asarray(_cy.potenz_zu_cheb_matrix_cy(int(N)), dtype=float)
    if exakte_brueche:
        Q = np.full((N, N), Fraction(0), dtype=object)
        one: Fraction | float = Fraction(1)
        half: Fraction | float = Fraction(1, 2)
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
    if zeige:
        _drucke_matrix("Inverse Power-Matrix Q (Monom -> Tschebyscheff)", Q)
    return Q


def cheb_zu_potenz(a_cheb: Sequence[float] | np.ndarray, ausgabe: bool | None = None) -> np.ndarray:
    a = np.asarray(a_cheb, dtype=float)
    P = cheb_zu_potenz_matrix(len(a), ausgabe=ausgabe)
    p = P @ a
    if _zeige(ausgabe):
        _drucke_vektor("Eingabe a (Tschebyscheff)", a)
        _drucke_vektor("Ergebnis p = P @ a (Monom)", p)
    return p


def potenz_zu_cheb(p_monom: Sequence[float] | np.ndarray, ausgabe: bool | None = None) -> np.ndarray:
    p = np.asarray(p_monom, dtype=float)
    Q = potenz_zu_cheb_matrix(len(p), ausgabe=ausgabe)
    a = Q @ p
    if _zeige(ausgabe):
        _drucke_vektor("Eingabe p (Monom)", p)
        _drucke_vektor("Ergebnis a = Q @ p (Tschebyscheff)", a)
    return a


def cheb_ableit_matrix(N: int, ausgabe: bool | None = None) -> np.ndarray:
    zeige = _zeige(ausgabe)
    if not zeige and _HAS_CY_EXT:
        return np.asarray(_cy.cheb_ableit_matrix_cy(int(N)), dtype=float)
    D = np.zeros((N, N), dtype=float)
    for k in range(N):
        for j in range(k + 1, N, 2):
            D[k, j] = float(j if k == 0 else 2 * j)
    if zeige:
        _drucke_matrix("Ableitungsmatrix D", D, stellen=1)
    return D


def cheb_ableit_matrix_int(N: int) -> list[list[int]]:
    D = [[0] * N for _ in range(N)]
    for k in range(N):
        for j in range(k + 1, N, 2):
            D[k][j] = j if k == 0 else 2 * j
    return D


def _matvec_int(M: list[list[int]], v: Sequence[int]) -> list[int]:
    return [sum(row[j] * v[j] for j in range(len(v)) if row[j] != 0) for row in M]


def cheb_mult_matrix(a_cheb: Sequence[float] | np.ndarray, ausgabe: bool | None = None) -> np.ndarray:
    zeige = _zeige(ausgabe)
    if not zeige and _HAS_CY_EXT:
        a_arr = np.ascontiguousarray(a_cheb, dtype=np.float64)
        if a_arr.ndim == 1:
            return np.asarray(_cy.cheb_mult_matrix_cy(a_arr), dtype=float)
    N = len(a_cheb)
    M = np.zeros((N, N), dtype=float)
    for j in range(N):
        for i in range(N):
            if i + j < N:
                M[i + j, j] += 0.5 * a_cheb[i]
            idx_diff = abs(i - j)
            if idx_diff < N:
                M[idx_diff, j] += 0.5 * a_cheb[i]
    if zeige:
        _drucke_vektor("Koeffizienten a", a_cheb)
        _drucke_matrix("Toeplitz-plus-Hankel-Matrix M_a", M)
    return M


def cheb_integrations_matrix(N: int, quadratisch: bool = False, ausgabe: bool | None = None) -> np.ndarray:
    zeige = _zeige(ausgabe)
    if not zeige and _HAS_CY_EXT:
        return np.asarray(_cy.cheb_integrations_matrix_cy(int(N), bool(quadratisch)), dtype=float)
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
    for j in range(N):
        I_mat[0, j] = sum(((-1.0) ** (k + 1)) * I_mat[k, j] for k in range(1, rows))
    if zeige:
        _drucke_matrix("Integrationsmatrix I_mat", I_mat)
    return I_mat


def cheb_gewichtsvektor_T(N: int, ausgabe: bool | None = None) -> np.ndarray:
    zeige = _zeige(ausgabe)
    if not zeige and _HAS_CY_EXT:
        return np.asarray(_cy.cheb_gewichtsvektor_T_cy(int(N)), dtype=float)
    w = np.zeros(N, dtype=float)
    for k in range(0, N, 2):
        w[k] = 2.0 / (1.0 - k * k)
    if zeige:
        _drucke_vektor("Gewichtsvektor w_T", w)
    return w


# Abschnitt 5: Nullstellensuche, Newton & Newton-Raphson-Tschebyscheff mit NTT

@dataclass
class NullstellenErgebnis:
    wurzeln_reell: np.ndarray
    wurzeln_komplex: np.ndarray
    alle_eigenwerte: np.ndarray
    methode: str
    residuen: np.ndarray


def cheb_colleague_matrix(a_cheb: Sequence[float] | np.ndarray, tol: float = 1e-14, ausgabe: bool | None = None) -> np.ndarray:
    zeige = _zeige(ausgabe)
    if not zeige and _HAS_CYTHON:
        a_arr = np.ascontiguousarray(a_cheb, dtype=np.float64)
        if a_arr.ndim == 1 and a_arr.size > 0:
            return np.asarray(_cy.cheb_colleague_matrix_cy(a_arr, tol=tol, balanced=False), dtype=float)
    c = cheb_trim(a_cheb, tol=tol)
    n = len(c) - 1
    if n <= 0:
        return np.zeros((0, 0), dtype=float)
    C = np.zeros((n, n), dtype=float)
    if n == 1:
        C[0, 0] = -c[0] / c[1]
    else:
        C[0, 1] = 1.0
        for i in range(1, n - 1):
            C[i, i - 1] = 0.5
            C[i, i + 1] = 0.5
        C[n - 1, n - 2] = 0.5
        C[n - 1, :] -= c[:-1] / (2.0 * c[n])
    if zeige:
        _drucke_vektor("Koeffizienten a (getrimmt)", c)
        _drucke_matrix("Colleague-Matrix C", C)
    return C


def cheb_colleague_matrix_balanced(a_cheb: Sequence[float] | np.ndarray, tol: float = 1e-14, ausgabe: bool | None = None) -> np.ndarray:
    zeige = _zeige(ausgabe)
    if not zeige and _HAS_CYTHON:
        a_arr = np.ascontiguousarray(a_cheb, dtype=np.float64)
        if a_arr.ndim == 1 and a_arr.size > 0:
            return np.asarray(_cy.cheb_colleague_matrix_cy(a_arr, tol=tol, balanced=True), dtype=float)
    C = cheb_colleague_matrix(a_cheb, tol=tol, ausgabe=False)
    if C.shape[0] > 1:
        s2 = math.sqrt(2.0)
        C[0, :] *= 1.0 / s2
        C[:, 0] *= s2
    if zeige:
        _drucke_matrix("Gebalancte Colleague-Matrix C_bal", C)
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


_VERFEINER_METHODEN: dict[str, int] = {"newton": 0, "mod_newton": 1, "halley": 2, "householder": 3}


def cheb_nullstellen_verfeinern_float(
    a_cheb: Sequence[float] | np.ndarray,
    startwerte: Sequence[float],
    methode: str = "halley",
    max_iter: int = 8,
    tol: float = 1e-15,
    ausgabe: bool | None = None,
) -> np.ndarray:
    sw = np.ascontiguousarray(startwerte, dtype=np.float64)
    a0 = np.ascontiguousarray(a_cheb, dtype=np.float64)
    if sw.size == 0 or a0.size == 0:
        return np.array([], dtype=float)
    D = cheb_ableit_matrix(len(a0), ausgabe=False)
    a1 = D @ a0
    zeige = _zeige(ausgabe)
    a2 = D @ a1 if ((_HAS_CYTHON and not zeige) or methode != "newton") else np.empty(0, dtype=float)
    a3 = D @ a2 if ((_HAS_CYTHON and not zeige) or methode == "householder") else np.empty(0, dtype=float)
    if not zeige and _HAS_CYTHON:
        return np.asarray(
            _cy.cheb_nullstellen_verfeinern_cy(a0, a1, a2, a3, sw, methode_id=_VERFEINER_METHODEN[methode], max_iter=max_iter, tol=tol),
            dtype=float,
        )
    f_scale = max(1.0, float(np.max(np.abs(a0))))
    ergebnisse: list[float] = []
    for idx_sw, t0 in enumerate(sw):
        t = float(t0)
        for it in range(1, max_iter + 1):
            f0 = clenshaw_eval(a0, t)
            f1 = clenshaw_eval(a1, t)
            if abs(f0) <= tol * f_scale:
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
            else:
                f2 = clenshaw_eval(a2, t)
                f3 = clenshaw_eval(a3, t)
                den = 6.0 * (f1**3) - 6.0 * f0 * f1 * f2 + (f0 * f0) * f3
                if den == 0.0:
                    break
                step = (3.0 * f0 * (2.0 * f1 * f1 - f0 * f2)) / den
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
    ausgabe: bool | None = None,
) -> NullstellenErgebnis:
    C = cheb_colleague_matrix_balanced(a_cheb, tol=trim_tol, ausgabe=ausgabe) if methode == "balanced" else cheb_colleague_matrix(a_cheb, tol=trim_tol, ausgabe=ausgabe)
    if C.size == 0:
        leer = np.array([], dtype=float)
        leer_c = np.array([], dtype=complex)
        return NullstellenErgebnis(leer, leer_c, leer_c, methode, leer)
    eig_t = np.linalg.eigvals(C)
    reell_mask = np.abs(eig_t.imag) <= imag_tol
    t_reell = eig_t[reell_mask].real
    t_komplex = eig_t[~reell_mask]
    if nur_im_intervall:
        t_reell = np.clip(t_reell[(t_reell >= -1.0 - rand_tol) & (t_reell <= 1.0 + rand_tol)], -1.0, 1.0)
    if verfeinern and len(t_reell) > 0:
        t_reell = cheb_nullstellen_verfeinern_float(a_cheb, t_reell, methode=verfeiner_methode, ausgabe=ausgabe)
        if nur_im_intervall:
            t_reell = np.clip(t_reell[(t_reell >= -1.0 - rand_tol) & (t_reell <= 1.0 + rand_tol)], -1.0, 1.0)
    t_reell = _deduplicate_sorted(t_reell, tol=merge_tol)
    x_reell = _t_zu_x(t_reell, a, b)
    x_komplex = _t_zu_x(t_komplex, a, b)
    residuen = np.array([abs(clenshaw_eval(a_cheb, float(t))) for t in t_reell], dtype=float)
    if _zeige(ausgabe):
        _drucke_vektor("Reelle Nullstellen", x_reell, stellen=12)
        _drucke_vektor("Residuen", residuen, stellen=3)
    return NullstellenErgebnis(x_reell, x_komplex, _t_zu_x(eig_t, a, b), methode, residuen)


def nullstellen_subdivision(
    f: Callable[[float], float],
    a: float,
    b: float,
    grad: int = 24,
    tol: float = 1e-13,
    max_tiefe: int = 12,
    ausgabe: bool | None = None,
) -> np.ndarray:
    span = max(1.0, b - a)
    merge_tol = 1e-9 * span
    rand_eps = 1e-9 * span
    gefunden: list[tuple[float, float]] = []
    def rek(xl: float, xr: float, tiefe: int) -> None:
        c = cheb_analyse(f, xl, xr, grad, ausgabe=False)
        scale = float(np.max(np.abs(c)))
        if scale == 0.0:
            return
        tail = float(np.max(np.abs(c[-3:]))) if len(c) >= 3 else 0.0
        if tail <= tol * scale or tiefe >= max_tiefe:
            erg = nullstellen_colleague(c, a=xl, b=xr, methode="balanced", nur_im_intervall=True, verfeinern=True, ausgabe=False)
            for root in erg.wurzeln_reell.tolist():
                gefunden.append((float(root), scale))
        else:
            mid = 0.5 * (xl + xr)
            rek(xl, mid, tiefe + 1)
            rek(mid, xr, tiefe + 1)
    rek(a, b, 0)
    if not gefunden:
        return np.array([], dtype=float)
    gefunden.sort(key=lambda item: item[0])
    merged = [gefunden[0]]
    for x_val, sc_val in gefunden[1:]:
        if abs(x_val - merged[-1][0]) <= merge_tol:
            merged[-1] = (0.5 * (merged[-1][0] + x_val), min(merged[-1][1], sc_val))
        else:
            merged.append((x_val, sc_val))
    roots = np.array([x for x, sc in merged if (a - rand_eps) <= x <= (b + rand_eps) and abs(f(float(x))) <= 1e-5 * sc], dtype=float)
    if _zeige(ausgabe):
        print(f"[nullstellen_subdivision] [{a}, {b}] -> {len(roots)} Nullstellen gefunden.")
        _drucke_vektor("Nullstellen", roots, stellen=10)
    return roots


def newton_raphson_tschebyschow_ntt(
    c: Sequence[int | float | str],
    e: Sequence[int],
    x0: int | float | str | None = None,
    stellen: int | None = None,
    puffer: int | None = None,
    max_iter: int = 100,
    ausgabe: bool | None = None,
) -> str:
    '''Newton-Raphson-Tschebyscheff-Verfahren (3. Ordnung) im NTT/CRT-Festkommaformat.'''
    stellen = _eff_stellen(stellen)
    puffer = _eff_puffer(puffer)
    gesamt_stellen = stellen + puffer
    EINS = 10**gesamt_stellen
    tol = 10 ** (puffer // 2)
    c_int = [zu_festkomma(val, gesamt_stellen) for val in c]
    e_int = [int(exp) for exp in e]
    edx = [exp - 1 for exp in e_int]
    edxdx = [exp - 2 for exp in e_int]
    cdx_int = [coeff * exp for coeff, exp in zip(c_int, e_int)]
    cdxdx_int = [coeff * exp for coeff, exp in zip(cdx_int, edx)]
    if x0 is None:
        zaehlermax = max(abs(val) for val in c_int[1:]) if len(c_int) > 1 else EINS
        nennermax = abs(c_int[0]) if c_int[0] != 0 else EINS
        x = (zaehlermax * EINS) // nennermax
    else:
        x = zu_festkomma(x0, gesamt_stellen)
    zeige = _zeige(ausgabe)
    if zeige:
        print(f"[newton_raphson_tschebyschow_ntt] Ziel: {stellen} Stellen, c={list(c)}, e={list(e)}")
    for schritt_nr in range(1, max_iter + 1):
        fx = sum(ntt_crt_mult_festkomma(val, ntt_crt_pow_festkomma(x, exp, gesamt_stellen, ausgabe=False), gesamt_stellen, ausgabe=False) for val, exp in zip(c_int, e_int) if val != 0)
        fpx = sum(ntt_crt_mult_festkomma(val, ntt_crt_pow_festkomma(x, exp, gesamt_stellen, ausgabe=False), gesamt_stellen, ausgabe=False) for val, exp in zip(cdx_int, edx) if val != 0 and exp >= 0)
        fppx = sum(ntt_crt_mult_festkomma(val, ntt_crt_pow_festkomma(x, exp, gesamt_stellen, ausgabe=False), gesamt_stellen, ausgabe=False) for val, exp in zip(cdxdx_int, edxdx) if val != 0 and exp >= 0)
        if fpx == 0:
            break
        num_u = fx * EINS
        den_u = fpx
        if den_u < 0:
            num_u, den_u = -num_u, -den_u
        u = _trunc_div(num_u, den_u)
        u2 = ntt_crt_mult_festkomma(u, u, gesamt_stellen, ausgabe=False)
        num_k = ntt_crt_mult_festkomma(fppx, u2, gesamt_stellen, ausgabe=False) * EINS
        den_k = 2 * fpx
        if den_k < 0:
            num_k, den_k = -num_k, -den_k
        korrektur = _trunc_div(num_k, den_k)
        if abs(u) > 0 and 2 * abs(korrektur) < abs(u):
            x_neu = x - u - korrektur
        else:
            x_neu = x - u
        diff = abs(x_neu - x)
        if zeige:
            genaue_stellen = max(0, gesamt_stellen - len(str(diff))) if diff > 0 else stellen
            print(f"  Iteration {schritt_nr:2d}: ca. {min(stellen, genaue_stellen):4d} genaue Nachkommastellen")
        x = x_neu
        if diff < tol:
            break
    return format_festkomma(x, stellen, puffer)


# Abschnitt 6: Flächenbilanz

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
    nullstellen_vorgegeben: Sequence[float] | None = None,
    ausgabe: bool | None = None,
) -> Flächenbilanz:
    c = np.asarray(a_cheb, dtype=float)
    if nullstellen_vorgegeben is None:
        raw_roots = nullstellen_colleague(c, a=a, b=b, methode="balanced", ausgabe=False).wurzeln_reell
    else:
        raw_roots = np.asarray(nullstellen_vorgegeben, dtype=float)
    eps = rand_tol * max(1.0, b - a)
    innen = _deduplicate_sorted([float(x) for x in raw_roots if (a + eps) < x < (b - eps)], tol=eps)
    grenzen = [a] + innen.tolist() + [b]
    F = cheb_integrations_matrix(len(c), quadratisch=False, ausgabe=False) @ c
    skal = 0.5 * (b - a)
    teilintervalle: list[tuple[float, float, float, str]] = []
    pos_sum = neg_sum = netto = gesamt = 0.0
    for xl, xr in zip(grenzen[:-1], grenzen[1:]):
        tl = _x_zu_t(float(xl), a, b)
        tr = _x_zu_t(float(xr), a, b)
        fl = float(skal * (clenshaw_eval(F, tr) - clenshaw_eval(F, tl)))
        typ = "+" if fl >= 0.0 else "-"
        teilintervalle.append((xl, xr, fl, typ))
        if fl >= 0.0:
            pos_sum += fl
        else:
            neg_sum += fl
        netto += fl
        gesamt += abs(fl)
    direkt = float(skal * (cheb_gewichtsvektor_T(len(c), ausgabe=False) @ c))
    bil = Flächenbilanz((a, b), innen, teilintervalle, pos_sum, neg_sum, netto, gesamt, direkt, abs(netto - direkt))
    if _zeige(ausgabe):
        print(f"[cheb_flächenbilanz] [{a}, {b}] -> netto={netto:.10g}, gesamt={gesamt:.10g}, fehler={bil.bilanz_fehler:.2e}")
    return bil


def cheb_flächenbilanz_funktion(
    f: Callable[[float], float],
    a: float,
    b: float,
    N: int = 32,
    ausgabe: bool | None = None,
) -> Flächenbilanz:
    c = cheb_analyse(f, a, b, N, ausgabe=False)
    roots = nullstellen_subdivision(f, a, b, ausgabe=False)
    return cheb_flächenbilanz(c, a=a, b=b, nullstellen_vorgegeben=roots, ausgabe=ausgabe)
