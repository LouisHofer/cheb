#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
Eigenständige Bibliothek für exakte NTT/CRT-Festkomma-Arithmetik,
transzendente Funktionen ohne Gleitkommazahlen, Pi-Algorithmen,
Tschebyscheff-Lineare-Algebra, Power- und Toeplitz-Matrizen,
Nullstellensuche (Colleague, Subdivision, Newton, Newton-Raphson-Tschebyscheff
mit NTT, Halley, Householder, Brent, Bisektion, Sekanten, NRC, System-Newton,
Levenberg-Marquardt) sowie bestimmte Integrale und Flächenbilanzen.

Die gesamte Arithmetik für hohe Genauigkeiten (z. B. 1000 Nachkommastellen)
arbeitet rein ganzzahlig mit Festkomma-Skalierung (Wert * 10**stellen).
Über die globale Variable AUSGABE = True (oder den Funktionsparameter
ausgabe=True/False) lassen sich sämtliche Zwischenschritte, Koeffizienten,
Toeplitz-plus-Hankel-Matrizen, Power-Matrizen und Lösungswege wie von Hand
nachvollziehbar ausgeben.
'''
from __future__ import annotations
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
import importlib
import math
import os
import sys
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union, overload
import numpy as np

if hasattr(sys, "set_int_max_str_digits"):  # Präzision bei Strings nicht auf 4300 Stellen limitieren (Standard)
    sys.set_int_max_str_digits(0)

# Typalias für Fließkomma-Sequenzen und NumPy-Arrays (verhindert Pylance-Fehler bei Sequence[float])
FloatSeq = Union[Sequence[float], np.ndarray]

# Globale Steuerung für ausführliche Schritt-für-Schritt-Ausgaben.
# Wenn eine Funktion mit ausgabe=None aufgerufen wird, gilt dieser Wert.
AUSGABE: bool = True
_DEFAULT_STELLEN: int = 60
STELLEN: int = _DEFAULT_STELLEN
PUFFER: int = 24
stellen: int = STELLEN  # Alias für bequemen Zugriff über ch.stellen = 6000

@dataclass
class RootResult:
    '''Ergebniscontainer für Nullstellenberechnungen (z. B. Ramanujan-NRC).
    Args:
        root: Gefundene Nullstelle.
        iterations: Anzahl durchgeführter Iterationen.
        converged: True, falls Konvergenzkriterium erfüllt wurde.
        residual: Betrag des Restwerts |f(root)|.
        history: Liste der durchlaufenen x-Werte.
    Returns:
        RootResult: Instanz des Ergebniscontainers.
    '''
    root: float
    iterations: int
    converged: bool
    residual: float
    history: List[float]

@dataclass
class Transform1D:
    '''Monotone Präprozessierungsabbildung x = phi(t) mit Ableitungen.
    Args:
        phi: Monotone Präprozessierungsfunktion x = phi(t).
        dphi: Erste Ableitung von phi.
        d2phi: Zweite Ableitung von phi.
        inv_phi: Umkehrfunktion t = inv_phi(x).
    Returns:
        Transform1D: Instanz mit allen Transformationsfunktionen.
    '''
    phi: Callable[[float], float]
    dphi: Callable[[float], float]
    d2phi: Callable[[float], float]
    inv_phi: Callable[[float], float]

def _ensure_str_digits(anzahl: int) -> None:
    '''Erhöht sys.set_int_max_str_digits automatisch, falls mehr als 4300 Ziffern nötig sind.
    Args:
        anzahl: Die benötigte Anzahl an Ziffern.
    Returns:
        None: Ändert nur die globale Python-Konfiguration.
    '''
    if not hasattr(sys, "get_int_max_str_digits"):
        return
    aktuell = sys.get_int_max_str_digits()
    if aktuell != 0 and anzahl > aktuell:
        sys.set_int_max_str_digits(anzahl + 1024)

def _eff_stellen(wert: int | None) -> int:
    '''Ermittelt die effektive Stellenzahl aus Parameter oder globalem STELLEN/stellen.
    Args:
        wert: Optionaler Parameter für die Stellenzahl. Bei None gilt der globale Wert.
    Returns:
        int: Effektive Stellenzahl.
    '''
    if wert is not None:
        return int(wert)
    # Beide globalen Variablen berücksichtigen (stellen hat Vorrang, falls verändert)
    if stellen != _DEFAULT_STELLEN:
        return int(stellen)
    return int(STELLEN)

def _eff_puffer(wert: int | None) -> int:
    '''Ermittelt den effektiven Schutzpuffer aus Parameter oder globaler Variable PUFFER.
    Args:
        wert: Optionaler Parameter für den Schutzpuffer. Bei None gilt PUFFER.
    Returns:
        int: Effektiver Schutzpuffer.
    '''
    return PUFFER if wert is None else int(wert)

_UINT64_LIMIT = 1 << 64
# Cython-Erweiterungen, die für die Basisfunktionalität erforderlich sind.
_CY_BASE_REQUIRED = ("poly_mult_mod", "ntt_crt_mult_festkomma_cy", "clenshaw_eval_cy", "cheb_colleague_matrix_cy", "cheb_nullstellen_verfeinern_cy")
# Cython-Erweiterungen, die optional für zusätzliche Funktionalität geladen werden.
_CY_EXT_REQUIRED = ("ntt_cy", "bbp_s_cy", "cheb_trim_cy", "cheb_mul_cy", "cheb_eval_vektor_T_cy", "cheb_vandermonde_matrix_cy", "cheb_zu_potenz_matrix_cy", "potenz_zu_cheb_matrix_cy", "cheb_ableit_matrix_cy", "cheb_mult_matrix_cy", "cheb_kollokation_matrix_cy", "cheb_integrations_matrix_cy", "cheb_gewichtsvektor_T_cy", "clenshaw_curtis_gewichte_cy")

def _has_attrs(obj: Any, names: Sequence[str]) -> bool:
    '''Prüft, ob ein geladenes Modul alle erwarteten Funktionsnamen bereitstellt.
    Args:
        obj: Das zu prüfende Modulobjekt.
        names: Sequenz der erwarteten Funktionsnamen.
    Returns:
        bool: True, wenn alle erwarteten Attribute vorhanden sind, sonst False.
    '''
    return all(hasattr(obj, name) for name in names)

# Prüfen, ob Cython-Erweiterungen verfügbar sind und ggf. laden.
_DISABLE_CYTHON = os.environ.get("CHEB_NO_CYTHON", "").strip().lower() in ("1", "true", "yes")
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
    '''Ermittelt effektiv, ob Zwischenschritte gedruckt werden sollen.
    Args:
        ausgabe: Optionales Flag. Bei None wird die globale Variable AUSGABE genutzt.
    Returns:
        bool: True, wenn Zwischenschritte ausgegeben werden sollen.
    '''
    return AUSGABE if ausgabe is None else bool(ausgabe)

def _trunc_div(num: int, den: int) -> int:
    '''Exakte Ganzzahldivision mit Rundung gegen 0 (setzt den > 0 voraus).
    Args:
        num: Zähler der Division.
        den: Positiver Nenner der Division.
    Returns:
        int: Symmetrisch gegen 0 gerundeter Quotient.
    '''
    # Im Unterschied zu // (gegen -Unendlich) bleibt das Vorzeichen bei alternierenden Reihen symmetrisch
    if den <= 0:
        raise ValueError("Nenner muss positiv sein.")
    return -(abs(num) // den) if num < 0 else (num // den)

def _drucke_matrix(name: str, M: Sequence[Sequence[Any]] | np.ndarray, stellen: int = 6) -> None:
    '''Druckt eine Matrix übersichtlich und ausgerichtet zur Hand-Nachvollziehbarkeit.
    Args:
        name: Anzeigename der Matrix.
        M: Die zu druckende Matrix.
        stellen: Anzahl der Nachkommastellen für Fließkommazahlen.
    Returns:
        None: Ausgabe erfolgt auf stdout.
    '''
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
    '''Druckt einen Koeffizienten- oder Ergebnisvektor sauber formatiert.
    Args:
        name: Anzeigename des Vektors.
        v: Die zu druckende Sequenz oder das Array.
        stellen: Anzahl signifikanter Stellen für Fließkommazahlen.
    Returns:
        None: Ausgabe erfolgt auf stdout.
    '''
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
PRIMES: list[tuple[int, int]] = [(998244353, 3), (1004535809, 3), (469762049, 3)]
_CRT_MODULE = [p for p, _ in PRIMES]  # Primzahlen für den Chinesischen Restsatz
_CRT_M = math.prod(_CRT_MODULE)  # Gesamtmodul als Produkt der Primzahlen
_CRT_BASIS = [(_CRT_M // m_i) * pow(_CRT_M // m_i, -1, m_i) for m_i in _CRT_MODULE]  # Vorberechnete CRT-Basen

def _ist_uint64_seq(seq: Sequence[int]) -> bool:
    '''Prüft, ob alle Elemente einer Ganzzahlsequenz im uint64-Bereich [0, 2^64) liegen.
    Args:
        seq: Die zu prüfende Ganzzahlsequenz.
    Returns:
        bool: True, falls alle Elemente gültige uint64-Werte sind.
    '''
    if isinstance(seq, np.ndarray):
        return seq.ndim == 1 and seq.dtype == np.uint64
    return all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) and 0 <= int(x) < _UINT64_LIMIT for x in seq)

def ntt(a: Sequence[int], mod: int, g: int, invert: bool = False, ausgabe: bool | None = None) -> list[int]:
    '''Iterative Cooley-Tukey Number Theoretic Transform (NTT) im endlichen Körper F_mod.
    Args:
        a: Eingabesequenz von Ganzzahlen (Länge muss Zweierpotenz sein).
        mod: Positives Modul für den endlichen Körper.
        g: Primitivwurzel modulo mod.
        invert: True für die inverse NTT (ohne 1/n-Skalierung).
        ausgabe: Optionaler Parameter zur Steuerung der Zwischenausgabe.
    Returns:
        list[int]: Transformierte Sequenz modulo mod.
    '''
    if mod <= 0:
        raise ValueError(f"Modulo muss positiv sein, erhalten: {mod}")
    n = len(a)
    if n == 0:
        return []
    if n > 1 and (n & (n - 1)) != 0:
        raise ValueError(f"Länge von a muss eine Zweierpotenz sein, erhalten: {n}")
    zeige = _zeige(ausgabe)
    # Schneller Cython-Pfad für uint64-Arrays ohne Zwischenausgabe
    if not zeige and _HAS_CY_EXT and n > 1 and mod < (1 << 32) and 0 <= g < _UINT64_LIMIT and _ist_uint64_seq(a):
        return list(_cy.ntt_cy(a, int(mod), int(g), bool(invert)))
    out = [int(x) % mod for x in a]
    if n == 1:  # Bei Länge 1 ist die NTT trivial das Element modulo mod
        return out
    # Bit-Reversal-Permutation für In-place-Cooley-Tukey-Butterflies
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
    # Iterative Butterfly-Stufen mit Blocklängen 2, 4, ..., n
    length = 2
    while length <= n:
        w_len = pow(g, (mod - 1) // length, mod)
        if invert:
            w_len = pow(w_len, mod - 2, mod)  # Modulares Inverses über Fermat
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

def ntt_rekursiv(a: Sequence[int], mod: int, g: int, invert: bool = False, ausgabe: bool | None = None) -> list[int]:
    '''Rekursive Cooley-Tukey-NTT als didaktische Referenz zu ntt.
    Args:
        a: Eingabesequenz von Ganzzahlen (Länge muss Zweierpotenz sein).
        mod: Modul für die NTT.
        g: Primitivwurzel modulo mod.
        invert: True für die inverse NTT (ohne 1/n-Skalierung).
        ausgabe: Optionaler Parameter zur Steuerung der Zwischenausgabe.
    Returns:
        list[int]: Transformierte Sequenz modulo mod.
    '''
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

def poly_mult_mod(a: Sequence[int], b: Sequence[int], mod: int, g: int, ausgabe: bool | None = None) -> list[int]:
    '''Multipliziert zwei ganzzahlige Polynome exakt modulo mod über den NTT-Faltungssatz.
    Args:
        a: Koeffizienten des ersten Polynoms.
        b: Koeffizienten des zweiten Polynoms.
        mod: Positives Modul für die Berechnung.
        g: Primitivwurzel modulo mod.
        ausgabe: Optionaler Parameter zur Steuerung der Zwischenausgabe.
    Returns:
        list[int]: Koeffizienten des Produktpolynoms modulo mod.
    '''
    if mod <= 0:
        raise ValueError(f"Modulo muss positiv sein, erhalten: {mod}")
    if len(a) == 0 or len(b) == 0:
        return []
    zeige = _zeige(ausgabe)
    if not zeige and _HAS_CYTHON and mod < (1 << 32) and 0 <= g < _UINT64_LIMIT and _ist_uint64_seq(a) and _ist_uint64_seq(b):
        return list(_cy.poly_mult_mod(a, b, int(mod), int(g)))
    target = len(a) + len(b) - 1
    n = 1
    while n < target:  # Kleinste Zweierpotenz >= target wählen (lineare Faltung)
        n <<= 1
    fa = ntt(list(a) + [0] * (n - len(a)), mod, g, ausgabe=False)
    fb = ntt(list(b) + [0] * (n - len(b)), mod, g, ausgabe=False)
    fc = [(fa[i] * fb[i]) % mod for i in range(n)]
    c = ntt(fc, mod, g, invert=True, ausgabe=False)
    inv_n = pow(n, mod - 2, mod)  # Normierung mit 1/n modulo mod
    ergebnis = [(x * inv_n) % mod for x in c[:target]]
    if zeige:
        print(f"[poly_mult_mod] mod={mod}, target={target}, n={n}, inv_n={inv_n}")
        print(f"  a = {list(a)[:12]}{' ...' if len(a) > 12 else ''}")
        print(f"  b = {list(b)[:12]}{' ...' if len(b) > 12 else ''}")
        print(f"  c = {ergebnis[:12]}{' ...' if len(ergebnis) > 12 else ''}")
    return ergebnis

def crt(reste: Sequence[int], module: Sequence[int] | None = None, ausgabe: bool | None = None) -> int:
    '''Rekonstruiert eine ganze Zahl exakt über den Chinesischen Restsatz (CRT).
    Args:
        reste: Liste der Reste modulo der jeweiligen Module.
        module: Optionale Modulliste. Bei None gelten die Standardmodule PRIMES.
        ausgabe: Optionaler Parameter zur Steuerung der Zwischenausgabe.
    Returns:
        int: Rekonstruierte ganze Zahl modulo Produkt der Module.
    '''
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

def ntt_crt_mult_festkomma(x_int: int, y_int: int, stellen: int, ausgabe: bool | None = None) -> int:
    '''Multipliziert zwei Festkommazahlen (Wert * 10**stellen) exakt über NTT + CRT.
    Args:
        x_int: Erste Festkommazahl als Ganzzahl.
        y_int: Zweite Festkommazahl als Ganzzahl.
        stellen: Anzahl der Nachkommastellen.
        ausgabe: Optionaler Parameter zur Steuerung der Zwischenausgabe.
    Returns:
        int: Produkt im selben Festkommaformat.
    '''
    if stellen < 0:
        raise ValueError("stellen darf nicht negativ sein.")
    if x_int == 0 or y_int == 0:
        return 0
    zeige = _zeige(ausgabe)
    if not zeige and _HAS_CYTHON:
        return int(_cy.ntt_crt_mult_festkomma_cy(int(x_int), int(y_int), int(stellen)))
    # Zerlegung in Ziffernblöcke zur Basis 1000 für exakte Faltung ohne Überlauf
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
    # Übertragspropagation zurück zur Ganzzahl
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

def ntt_crt_pow_festkomma(x_int: int, exp: int, stellen: int, ausgabe: bool | None = None) -> int:
    '''Berechnet x**exp in O(log |exp|) Multiplikationen per binärer Exponentiation und NTT/CRT.
    Args:
        x_int: Basis als Festkommazahl.
        exp: Ganzzahliger Exponent.
        stellen: Anzahl der Nachkommastellen.
        ausgabe: Optionaler Schalter für Debug-Ausgaben.
    Returns:
        int: Ergebnis als Festkommazahl.
    '''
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
    # Binäre Exponentiation (Square-and-Multiply)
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
    '''Wandelt int, float, NumPy-Skalare oder Dezimal-Strings verlustfrei in Festkomma um.
    Args:
        wert: Umzuwandelnder Eingabewert.
        gesamt_stellen: Anzahl der Nachkommastellen im Festkommaformat.
    Returns:
        int: Skalierte Festkommazahl (wert * 10**gesamt_stellen).
    '''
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
    '''Berechnet die exakte Festkomma-Quadratwurzel sqrt(a) ohne Gleitkommazahlen.
    Args:
        a_int: Radikand im Festkommaformat (>= 0).
        stellen: Anzahl der Nachkommastellen.
    Returns:
        int: Quadratwurzel im Festkommaformat.
    '''
    if stellen < 0:
        raise ValueError("stellen darf nicht negativ sein.")
    if a_int < 0:
        raise ValueError("Wurzel aus negativer Zahl ist nicht reell.")
    if a_int == 0:
        return 0
    return math.isqrt(a_int * (10**stellen))

def format_festkomma(val_int: int, stellen: int | None = None, puffer: int = 0) -> str:
    '''Schneidet den internen Schutzpuffer ab und formatiert eine Festkommazahl als Dezimal-String.
    Args:
        val_int: Wert im Festkommaformat.
        stellen: Optionale Anzahl der Nachkommastellen.
        puffer: Anzahl abzuschneidender interner Pufferstellen.
    Returns:
        str: Formatierter Dezimal-String.
    '''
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
def sin_cos_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> tuple[int, int]:
    '''Berechnet (sin(x), cos(x)) im exakten Integer-Festkommaformat ohne float.
    Args:
        x_int: Argument x im Festkommaformat.
        gesamt_stellen: Anzahl der Nachkommastellen.
        ausgabe: Optionaler Parameter zur Zwischenausgabe.
    Returns:
        tuple[int, int]: Tupel (sin(x), cos(x)) im Festkommaformat.
    '''
    if gesamt_stellen < 0:
        raise ValueError("gesamt_stellen darf nicht negativ sein.")
    eins_out = 10**gesamt_stellen
    if x_int == 0:
        return 0, eins_out
    negativ = x_int < 0
    abs_x = abs(x_int)
    # Argumentreduktion durch k-faches Halbieren bis |r| <= 0.01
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
    # Parallele Taylor-Reihen für sin(r) und cos(r)
    while term_c != 0 or term_s != 0:
        if term_c != 0:
            term_c = _trunc_div(-ntt_crt_mult_festkomma(term_c, r2, intern, ausgabe=False), (2 * m - 1) * (2 * m))
            cos_v += term_c
        if term_s != 0:
            term_s = _trunc_div(-ntt_crt_mult_festkomma(term_s, r2, intern, ausgabe=False), (2 * m) * (2 * m + 1))
            sin_v += term_s
        m += 1
    # Rekonstruktion über k-fache Doppelwinkelformeln (cos(2x), sin(2x))
    for _ in range(k):
        cos_neu = ntt_crt_mult_festkomma(cos_v, cos_v, intern, ausgabe=False) - ntt_crt_mult_festkomma(sin_v, sin_v, intern, ausgabe=False)
        sin_neu = 2 * ntt_crt_mult_festkomma(sin_v, cos_v, intern, ausgabe=False)
        cos_v, sin_v = cos_neu, sin_neu
    sin_out = _trunc_div(sin_v, skal)
    cos_out = _trunc_div(cos_v, skal)
    if _zeige(ausgabe):
        print(f"[sin_cos_ntt] Halbierungen k={k}, Taylor-Terme m={m - 1}, intern={intern} Stellen")
    return (-sin_out if negativ else sin_out), cos_out

def sin_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    '''Berechnet den Sinuswert von x im Festkommaformat.
    Args:
        x_int: Argument x im Festkommaformat.
        gesamt_stellen: Gesamtanzahl der Nachkommastellen.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        int: sin(x) im Festkommaformat.
    '''
    return sin_cos_ntt(x_int, gesamt_stellen, ausgabe=ausgabe)[0]

def cos_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    '''Berechnet den Kosinuswert von x im Festkommaformat.
    Args:
        x_int: Argument x im Festkommaformat.
        gesamt_stellen: Gesamtanzahl der Nachkommastellen.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        int: cos(x) im Festkommaformat.
    '''
    return sin_cos_ntt(x_int, gesamt_stellen, ausgabe=ausgabe)[1]

def tan_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    '''Berechnet den Tangenswert von x im Festkommaformat.
    Args:
        x_int: Argument x im Festkommaformat.
        gesamt_stellen: Gesamtanzahl der Nachkommastellen.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        int: tan(x) im Festkommaformat.
    '''
    s, c = sin_cos_ntt(x_int, gesamt_stellen, ausgabe=ausgabe)
    if c == 0:
        raise ZeroDivisionError("tan(x) hat hier eine Polstelle (cos(x) == 0).")
    num = s * (10**gesamt_stellen)
    if c < 0:
        num, c = -num, -c
    return _trunc_div(num, c)

def exp_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    '''Berechnet die Exponentialfunktion exp(x) im Festkommaformat.
    Args:
        x_int: Argument x im Festkommaformat.
        gesamt_stellen: Gesamtanzahl der Nachkommastellen.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        int: exp(x) im Festkommaformat.
    '''
    if gesamt_stellen < 0:
        raise ValueError("gesamt_stellen darf nicht negativ sein.")
    eins_out = 10**gesamt_stellen
    if x_int == 0:
        return eins_out
    negativ = x_int < 0
    abs_x = abs(x_int)
    # Argumentreduktion durch k-faches Halbieren bis r <= 0.01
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
    # Rekonstruktion durch k-faches Quadrieren: exp(x) = (exp(x / 2^k))^(2^k)
    for _ in range(k):
        summe = ntt_crt_mult_festkomma(summe, summe, intern, ausgabe=False)
    if negativ:
        summe = (EINS * EINS) // summe
    if _zeige(ausgabe):
        print(f"[exp_ntt] Halbierungen k={k}, Taylor-Terme m={m - 1}, intern={intern} Stellen")
    return summe // skal

def sinh_cosh_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> tuple[int, int]:
    '''Berechnet Sinus und Kosinus hyperbolicus von x im Festkommaformat.
    Args:
        x_int: Argument x im Festkommaformat.
        gesamt_stellen: Gesamtanzahl der Nachkommastellen.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        tuple[int, int]: Tupel (sinh(x), cosh(x)) im Festkommaformat.
    '''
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
    '''Berechnet den inversen hyperbolischen Tangens artanh(x) für |x| < 1 im Festkommaformat.
    Args:
        x_int: Argument x im Festkommaformat mit |x| < 1.
        gesamt_stellen: Gesamtanzahl der Nachkommastellen.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        int: artanh(x) im Festkommaformat.
    '''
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
    # Argumentreduktion mit der Halbierungsidentität für artanh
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
    '''Berechnet den natürlichen Logarithmus ln(x) für x > 0 im Festkommaformat.
    Args:
        x_int: Positives Argument x im Festkommaformat.
        gesamt_stellen: Gesamtanzahl der Nachkommastellen.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        int: ln(x) im Festkommaformat.
    '''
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
    # Skalierung per Zweierpotenz in den Bereich [0.5, 2.0]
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
    '''Berechnet den Logarithmus von x zur beliebigen Basis im Festkommaformat.
    Args:
        x_int: Positives Argument x im Festkommaformat.
        basis_int: Basis (> 0, != 1) im Festkommaformat.
        gesamt_stellen: Gesamtanzahl der Nachkommastellen.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        int: log_basis(x) im Festkommaformat.
    '''
    ln_b = ln_ntt(basis_int, gesamt_stellen, ausgabe=ausgabe)
    if ln_b == 0:
        raise ValueError("Logarithmusbasis darf nicht 1 sein.")
    num = ln_ntt(x_int, gesamt_stellen, ausgabe=ausgabe) * (10**gesamt_stellen)
    if ln_b < 0:
        num, ln_b = -num, -ln_b
    return _trunc_div(num, ln_b)

def log10_ntt(x_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    '''Berechnet den dekadischen Logarithmus log10(x) im Festkommaformat.
    Args:
        x_int: Positives Argument x im Festkommaformat.
        gesamt_stellen: Gesamtanzahl der Nachkommastellen.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        int: log10(x) im Festkommaformat.
    '''
    return log_ntt(x_int, 10 * (10**gesamt_stellen), gesamt_stellen, ausgabe=ausgabe)

def pow_reell_ntt(x_int: int, alpha_int: int, gesamt_stellen: int, ausgabe: bool | None = None) -> int:
    '''Berechnet x**alpha für reelle Exponenten alpha über exp(alpha * ln(x)) im Festkommaformat.
    Args:
        x_int: Positiver Basiswert im Festkommaformat.
        alpha_int: Reeller Exponent im Festkommaformat.
        gesamt_stellen: Gesamtanzahl der Nachkommastellen.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        int: x**alpha im Festkommaformat.
    '''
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
    '''Berechnet Pi mit dem Newton-Verfahren über sin(x) = 0 im Festkommaformat.
    Args:
        stellen: Gewünschte Anzahl der Nachkommastellen.
        puffer: Zusätzlicher interner Schutzpuffer.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        tuple[str, int]: Dezimal-String von Pi und Anzahl der Iterationen.
    '''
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
    '''Berechnet Pi mit der Ramanujan-Reihe im Festkommaformat.
    Args:
        stellen: Gewünschte Anzahl der Nachkommastellen.
        puffer: Zusätzlicher interner Schutzpuffer.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        tuple[str, int]: Dezimal-String von Pi und Anzahl der Reihenglieder.
    '''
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
    '''Berechnet Pi mit der Chudnovsky-Reihe im Festkommaformat.
    Args:
        stellen: Gewünschte Anzahl der Nachkommastellen.
        puffer: Zusätzlicher interner Schutzpuffer.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        tuple[str, int]: Dezimal-String von Pi und Anzahl der Reihenglieder.
    '''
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
    '''Berechnet Hexadezimalstellen von Pi ab Position n nach der BBP-Formel.
    Args:
        n: Nullbasierte Position der ersten Hexadezimalstelle nach dem Punkt.
        anzahl: Anzahl zu berechnender Hexadezimalstellen.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        str: Berechnete Hexadezimalstellen als String.
    '''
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
def _t_zu_x(t: Union[np.ndarray, float], a: float, b: float) -> Union[np.ndarray, float]:
    '''Transformiert normierte Tschebyscheff-Koordinaten t in [-1, 1] nach [a, b].
    Args:
        t: Skalar oder Array im Referenzintervall [-1, 1].
        a: Linke Zielgrenze.
        b: Rechte Zielgrenze.
    Returns:
        Union[np.ndarray, float]: Transformierte Koordinaten x in [a, b].
    '''
    return 0.5 * (a + b) + 0.5 * (b - a) * t

@overload
def _x_zu_t(x: float, a: float, b: float) -> float: ...
@overload
def _x_zu_t(x: np.ndarray, a: float, b: float) -> np.ndarray: ...
def _x_zu_t(x: Union[np.ndarray, float], a: float, b: float) -> Union[np.ndarray, float]:
    '''Transformiert Koordinaten x in [a, b] in das Tschebyscheff-Intervall [-1, 1].
    Args:
        x: Skalar oder Array im Intervall [a, b].
        a: Linke Intervallgrenze.
        b: Rechte Intervallgrenze (muss != a sein).
    Returns:
        Union[np.ndarray, float]: Normierte Koordinaten t in [-1, 1].
    '''
    if b == a:
        raise ValueError("Intervallgrenzen a und b dürfen nicht gleich sein.")
    return (2.0 * x - (a + b)) / (b - a)

def cheb_analyse(f: Callable[[float], float], a: float, b: float, N: int, ausgabe: bool | None = None) -> np.ndarray:
    '''Berechnet Tschebyscheff-Koeffizienten von f auf [a, b] an den Gauss-Tschebyscheff-Knoten.
    Args:
        f: Zu analysierende Funktion.
        a: Linke Intervallgrenze.
        b: Rechte Intervallgrenze.
        N: Anzahl der Tschebyscheff-Knoten bzw. Koeffizienten.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        np.ndarray: Vektor der Tschebyscheff-Koeffizienten.
    '''
    k = np.arange(N)
    theta = np.pi * (2 * k + 1) / (2 * N)
    x_k = _t_zu_x(np.cos(theta), a, b)
    f_vals = np.array([f(float(x)) for x in x_k], dtype=float)
    # Diskrete Kosinustransformation (DCT-II) per Matrixprodukt
    n = np.arange(N)[:, None]
    C = (2.0 / N) * np.cos(n * theta[None, :])
    C[0, :] *= 0.5
    coeffs = C @ f_vals
    if _zeige(ausgabe):
        print(f"[cheb_analyse] Intervall [{a}, {b}], N={N}")
        _drucke_vektor("Koeffizienten a", coeffs)
    return coeffs

@overload
def clenshaw_eval(a_cheb: FloatSeq, t: float) -> float: ...
@overload
def clenshaw_eval(a_cheb: FloatSeq, t: complex) -> complex: ...
def clenshaw_eval(a_cheb: FloatSeq, t: Union[float, complex]) -> Union[float, complex]:
    '''Wertet eine Tschebyscheff-Reihe am Punkt t mit dem Clenshaw-Algorithmus aus.
    Args:
        a_cheb: Tschebyscheff-Koeffizienten (Sequenz oder NumPy-Array).
        t: Reeller oder komplexer Auswertungspunkt in [-1, 1].
    Returns:
        Union[float, complex]: Funktionswert (float für reelles t, complex für komplexes t).
    '''
    n = len(a_cheb)
    if n == 0:
        return 0.0j if isinstance(t, complex) else 0.0
    if _HAS_CYTHON and isinstance(a_cheb, np.ndarray) and a_cheb.ndim == 1 and a_cheb.dtype == np.float64 and a_cheb.flags.c_contiguous and isinstance(t, (int, float, np.integer, np.floating)) and not isinstance(t, bool):
        return float(_cy.clenshaw_eval_cy(a_cheb, float(t)))
    # Getrennte Zweige garantieren typsichere Rückgabe ohne Type-Cast
    if isinstance(t, complex):
        d_next_c = 0.0j
        d_next2_c = 0.0j
        for k in range(n - 1, 0, -1):
            d_curr_c = float(a_cheb[k]) + 2.0 * t * d_next_c - d_next2_c
            d_next2_c = d_next_c
            d_next_c = d_curr_c
        return complex(float(a_cheb[0]) + t * d_next_c - d_next2_c)
    d_next = 0.0
    d_next2 = 0.0
    for k in range(n - 1, 0, -1):
        d_curr = float(a_cheb[k]) + 2.0 * t * d_next - d_next2
        d_next2 = d_next
        d_next = d_curr
    return float(a_cheb[0]) + t * d_next - d_next2

def clenshaw_eval_ntt(a_int: Sequence[int], t_int: int, gesamt_stellen: int) -> int:
    '''Wertet eine Tschebyscheff-Reihe exakt im NTT/CRT-Festkommaformat per Clenshaw aus.
    Args:
        a_int: Tschebyscheff-Koeffizienten als Festkomma-Ganzzahlen.
        t_int: Auswertungspunkt als Festkomma-Ganzzahl.
        gesamt_stellen: Gesamtanzahl der Nachkommastellen.
    Returns:
        int: Ausgewerteter Funktionswert im Festkommaformat.
    '''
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

def cheb_trim(a_cheb: FloatSeq, tol: float = 1e-14) -> np.ndarray:
    '''Entfernt führende vernachlässigbar kleine Tschebyscheff-Koeffizienten am Ende.
    Args:
        a_cheb: Tschebyscheff-Koeffizienten.
        tol: Relative Toleranz bezüglich des größten Betrags.
    Returns:
        np.ndarray: Getrimmtes Koeffizienten-Array (mindestens Länge 1).
    '''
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
    '''Erzeugt die Transformationsmatrix P von Tschebyscheff- in Monombasis.
    Args:
        N: Dimension der quadratischen Matrix.
        exakt_int: True für exakte Python-Ganzzahlen (dtype=object).
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        np.ndarray: Power-Matrix P (Tschebyscheff -> Monom).
    '''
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
    # Drei-Term-Rekursion: T_k(x) = 2x T_{k-1}(x) - T_{k-2}(x)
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
    '''Erzeugt die inverse Transformationsmatrix Q von Monom- in Tschebyscheff-Basis.
    Args:
        N: Dimension der quadratischen Matrix.
        exakte_brueche: True für exakte Brüche (Fraction, dtype=object).
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        np.ndarray: Matrix Q (Monom -> Tschebyscheff).
    '''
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
    # Multiplikation mit x in Tschebyscheff-Basis: x*T_j = 0.5*(T_{j+1} + T_{|j-1|})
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

def cheb_zu_potenz(a_cheb: FloatSeq, ausgabe: bool | None = None) -> np.ndarray:
    '''Wandelt Tschebyscheff-Koeffizienten in Monom-Koeffizienten um.
    Args:
        a_cheb: Tschebyscheff-Koeffizienten.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        np.ndarray: Monom-Koeffizienten p = P @ a.
    '''
    a = np.asarray(a_cheb, dtype=float)
    P = cheb_zu_potenz_matrix(len(a), ausgabe=ausgabe)
    p = P @ a
    if _zeige(ausgabe):
        _drucke_vektor("Eingabe a (Tschebyscheff)", a)
        _drucke_vektor("Ergebnis p = P @ a (Monom)", p)
    return p

def potenz_zu_cheb(p_monom: FloatSeq, ausgabe: bool | None = None) -> np.ndarray:
    '''Wandelt Monom-Koeffizienten in Tschebyscheff-Koeffizienten um.
    Args:
        p_monom: Monom-Koeffizienten.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        np.ndarray: Tschebyscheff-Koeffizienten a = Q @ p.
    '''
    p = np.asarray(p_monom, dtype=float)
    Q = potenz_zu_cheb_matrix(len(p), ausgabe=ausgabe)
    a = Q @ p
    if _zeige(ausgabe):
        _drucke_vektor("Eingabe p (Monom)", p)
        _drucke_vektor("Ergebnis a = Q @ p (Tschebyscheff)", a)
    return a

def cheb_ableit_matrix(N: int, ausgabe: bool | None = None) -> np.ndarray:
    '''Erzeugt die Spektral-Ableitungsmatrix D für Tschebyscheff-Reihen (float).
    Args:
        N: Dimension der quadratischen Matrix.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        np.ndarray: Ableitungsmatrix D.
    '''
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
    '''Erzeugt die exakte Tschebyscheff-Ableitungsmatrix D als verschachtelte Ganzzahlliste.
    Args:
        N: Dimension der quadratischen Matrix.
    Returns:
        list[list[int]]: Ableitungsmatrix D mit exakten int-Einträgen.
    '''
    D = [[0] * N for _ in range(N)]
    for k in range(N):
        for j in range(k + 1, N, 2):
            D[k][j] = j if k == 0 else 2 * j
    return D

def _matvec_int(M: list[list[int]], v: Sequence[int]) -> list[int]:
    '''Multipliziert eine exakte Ganzzahlmatrix mit einem Ganzzahlvektor.
    Args:
        M: Ganzzahlmatrix (Zeilenlisten).
        v: Ganzzahlvektor.
    Returns:
        list[int]: Produktvektor M @ v.
    '''
    return [sum(row[j] * v[j] for j in range(len(v)) if row[j] != 0) for row in M]

def cheb_mult_matrix(a_cheb: FloatSeq, ausgabe: bool | None = None) -> np.ndarray:
    '''Erzeugt die Toeplitz-plus-Hankel-Multiplikationsmatrix M_a für Tschebyscheff-Reihen.
    Args:
        a_cheb: Tschebyscheff-Koeffizienten des ersten Faktors.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        np.ndarray: Matrix M_a mit M_a @ b = Produkt (abgeschnitten auf Länge N).
    '''
    zeige = _zeige(ausgabe)
    if not zeige and _HAS_CY_EXT:
        a_arr = np.ascontiguousarray(a_cheb, dtype=np.float64)
        if a_arr.ndim == 1:
            return np.asarray(_cy.cheb_mult_matrix_cy(a_arr), dtype=float)
    N = len(a_cheb)
    M = np.zeros((N, N), dtype=float)
    for j in range(N):
        for i in range(N):
            val = float(a_cheb[i])
            if i + j < N:
                M[i + j, j] += 0.5 * val
            idx_diff = abs(i - j)
            if idx_diff < N:
                M[idx_diff, j] += 0.5 * val
    if zeige:
        _drucke_vektor("Koeffizienten a", a_cheb)
        _drucke_matrix("Toeplitz-plus-Hankel-Matrix M_a", M)
    return M

def cheb_integrations_matrix(N: int, quadratisch: bool = False, ausgabe: bool | None = None) -> np.ndarray:
    '''Erzeugt die Integrationsmatrix I_mat für Tschebyscheff-Reihen (Normierung F(-1) = 0).
    Args:
        N: Anzahl der Eingabe-Koeffizienten.
        quadratisch: True für Form (N, N), sonst (N + 1, N).
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        np.ndarray: Integrationsmatrix I_mat.
    '''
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
    # Integrationskonstante so wählen, dass die Stammfunktion bei t = -1 verschwindet
    for j in range(N):
        I_mat[0, j] = sum(((-1.0) ** (k + 1)) * I_mat[k, j] for k in range(1, rows))
    if zeige:
        _drucke_matrix("Integrationsmatrix I_mat", I_mat)
    return I_mat

def cheb_gewichtsvektor_T(N: int, ausgabe: bool | None = None) -> np.ndarray:
    '''Erzeugt den Gewichtsvektor w_T für das exakte Integral über [-1, 1].
    Args:
        N: Anzahl der Tschebyscheff-Koeffizienten.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        np.ndarray: Gewichtsvektor w_T mit w_T[k] = 2/(1 - k^2) für gerade k.
    '''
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
    '''Ergebniscontainer für die Nullstellensuche über die Colleague-Matrix.
    Args:
        wurzeln_reell: Gefundene reelle Nullstellen in [a, b] (oder alle reellen).
        wurzeln_komplex: Komplexe Eigenwerte außerhalb von imag_tol.
        alle_eigenwerte: Alle transformierten Eigenwerte der Colleague-Matrix.
        methode: Verwendete Colleague-Konstruktion ("balanced" oder Standard).
        residuen: Beträge |p(t_i)| an den reellen Nullstellen.
    Returns:
        NullstellenErgebnis: Instanz des Ergebniscontainers.
    '''
    wurzeln_reell: np.ndarray
    wurzeln_komplex: np.ndarray
    alle_eigenwerte: np.ndarray
    methode: str
    residuen: np.ndarray

def cheb_colleague_matrix(a_cheb: FloatSeq, tol: float = 1e-14, ausgabe: bool | None = None) -> np.ndarray:
    '''Erzeugt die Colleague-Matrix einer Tschebyscheff-Reihe.
    Args:
        a_cheb: Tschebyscheff-Koeffizienten.
        tol: Toleranz für das Trimmen kleiner Endkoeffizienten.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        np.ndarray: Quadratische Colleague-Matrix C.
    '''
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

def cheb_colleague_matrix_balanced(a_cheb: FloatSeq, tol: float = 1e-14, ausgabe: bool | None = None) -> np.ndarray:
    '''Erzeugt die diagonal gebalancte Colleague-Matrix einer Tschebyscheff-Reihe.
    Args:
        a_cheb: Tschebyscheff-Koeffizienten.
        tol: Toleranz für das Trimmen kleiner Endkoeffizienten.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        np.ndarray: Gebalancte Colleague-Matrix C_bal.
    '''
    zeige = _zeige(ausgabe)
    if not zeige and _HAS_CYTHON:
        a_arr = np.ascontiguousarray(a_cheb, dtype=np.float64)
        if a_arr.ndim == 1 and a_arr.size > 0:
            return np.asarray(_cy.cheb_colleague_matrix_cy(a_arr, tol=tol, balanced=True), dtype=float)
    C = cheb_colleague_matrix(a_cheb, tol=tol, ausgabe=False)
    if C.shape[0] > 1:
        s2 = math.sqrt(2.0)  # Ähnlichkeitstransformation verbessert die Eigenwert-Kondition
        C[0, :] *= 1.0 / s2
        C[:, 0] *= s2
    if zeige:
        _drucke_matrix("Gebalancte Colleague-Matrix C_bal", C)
    return C

def _deduplicate_sorted(werte: FloatSeq, tol: float) -> np.ndarray:
    '''Sortiert Werte und verschmilzt benachbarte Einträge innerhalb der Toleranz tol.
    Args:
        werte: Eingabewerte (Sequenz oder NumPy-Array).
        tol: Absoluter Abstand für das Zusammenführen von Duplikaten.
    Returns:
        np.ndarray: Sortierte, deduplizierte Werte.
    '''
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

def cheb_nullstellen_verfeinern_float(a_cheb: FloatSeq, startwerte: FloatSeq, methode: str = "halley", max_iter: int = 8, tol: float = 1e-15, ausgabe: bool | None = None) -> np.ndarray:
    '''Verfeinert genäherte Nullstellen einer Tschebyscheff-Reihe iterativ im Referenzintervall.
    Args:
        a_cheb: Tschebyscheff-Koeffizienten des Polynoms.
        startwerte: Startwerte für die Nullstellen in [-1, 1].
        methode: Verfahren ("newton", "mod_newton", "halley" oder "householder").
        max_iter: Maximale Anzahl an Iterationen je Startwert.
        tol: Konvergenztoleranz für Residuum und Schrittweite.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        np.ndarray: Array der verfeinerten Nullstellen.
    '''
    if methode not in _VERFEINER_METHODEN:
        raise ValueError(f"Unbekannte Verfeinerungsmethode: {methode}")
    sw = np.ascontiguousarray(startwerte, dtype=np.float64)
    a0 = np.ascontiguousarray(a_cheb, dtype=np.float64)
    if sw.size == 0 or a0.size == 0:
        return np.array([], dtype=float)
    # Ableitungspolynome einmalig per Spektralmatrix berechnen
    D = cheb_ableit_matrix(len(a0), ausgabe=False)
    a1 = D @ a0
    zeige = _zeige(ausgabe)
    a2 = D @ a1 if ((_HAS_CYTHON and not zeige) or methode != "newton") else np.empty(0, dtype=float)
    a3 = D @ a2 if ((_HAS_CYTHON and not zeige) or methode == "householder") else np.empty(0, dtype=float)
    if not zeige and _HAS_CYTHON:
        return np.asarray(_cy.cheb_nullstellen_verfeinern_cy(a0, a1, a2, a3, sw, methode_id=_VERFEINER_METHODEN[methode], max_iter=max_iter, tol=tol), dtype=float)
    f_scale = max(1.0, float(np.max(np.abs(a0))))
    ergebnisse: list[float] = []
    for t0 in sw:
        t = float(t0)
        for _ in range(max_iter):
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
            else:  # Householder-Verfahren 3. Ordnung
                f2 = clenshaw_eval(a2, t)
                f3 = clenshaw_eval(a3, t)
                den = 6.0 * (f1**3) - 6.0 * f0 * f1 * f2 + (f0 * f0) * f3
                if den == 0.0:
                    break
                step = (3.0 * f0 * (2.0 * f1 * f1 - f0 * f2)) / den
            if abs(step) > 0.25:  # Schutz gegen Wegspringen von der Ausgangswurzel
                break
            t -= step
            if abs(step) <= tol * max(1.0, abs(t)):
                break
        ergebnisse.append(t)
    return np.array(ergebnisse, dtype=float)

def nullstellen_colleague(a_cheb: FloatSeq, a: float = -1.0, b: float = 1.0, methode: str = "balanced", imag_tol: float = 1e-7, rand_tol: float = 1e-9, merge_tol: float = 1e-9, nur_im_intervall: bool = True, verfeinern: bool = True, verfeiner_methode: str = "mod_newton", trim_tol: float = 1e-14, ausgabe: bool | None = None) -> NullstellenErgebnis:
    '''Berechnet Nullstellen eines Tschebyscheff-Polynoms über die Eigenwerte der Colleague-Matrix.
    Args:
        a_cheb: Koeffizienten in Tschebyscheff-Basis.
        a: Linke Intervallgrenze.
        b: Rechte Intervallgrenze.
        methode: "balanced" für gebalancte Matrix, sonst Standard.
        imag_tol: Maximale Größe des Imaginärteils für reelle Nullstellen.
        rand_tol: Toleranz an den Intervallrändern [-1, 1].
        merge_tol: Toleranz zum Zusammenführen mehrfacher/naher Wurzeln.
        nur_im_intervall: True filtert reelle Nullstellen auf [a, b].
        verfeinern: True startet anschließende lokale Nachverfeinerung.
        verfeiner_methode: Methode für cheb_nullstellen_verfeinern_float.
        trim_tol: Toleranz beim Trimmen der Colleague-Matrix.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        NullstellenErgebnis: Reelle, komplexe und alle Nullstellen samt Residuen.
    '''
    C = cheb_colleague_matrix_balanced(a_cheb, tol=trim_tol, ausgabe=ausgabe) if methode == "balanced" else cheb_colleague_matrix(a_cheb, tol=trim_tol, ausgabe=ausgabe)
    if C.size == 0:
        leer = np.array([], dtype=float)
        leer_c = np.array([], dtype=complex)
        return NullstellenErgebnis(leer, leer_c, leer_c, methode, leer)
    # Explizite Typisierung über np.imag/np.real vermeidet Pylance-Stubfehler auf ndarray.imag/.real
    eig_t = np.asarray(np.linalg.eigvals(C), dtype=np.complex128)
    reell_mask = np.abs(np.imag(eig_t)) <= imag_tol
    t_reell = np.asarray(np.real(eig_t[reell_mask]), dtype=float)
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

def nullstellen_subdivision(f: Callable[[float], float], a: float, b: float, grad: int = 24, tol: float = 1e-13, max_tiefe: int = 12, ausgabe: bool | None = None) -> np.ndarray:
    '''Findet alle reellen Nullstellen von f auf [a, b] per adaptiver Tschebyscheff-Unterteilung.
    Args:
        f: Zu untersuchende Funktion.
        a: Linke Intervallgrenze.
        b: Rechte Intervallgrenze.
        grad: Anzahl der Tschebyscheff-Koeffizienten pro Teilintervall.
        tol: Toleranzkriterium für die Endkoeffizienten.
        max_tiefe: Maximale Rekursionstiefe der Intervallteilung.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        np.ndarray: Sortiertes Array der gefundenen Nullstellen in [a, b].
    '''
    span = max(1.0, b - a)
    merge_tol = 1e-9 * span
    rand_eps = 1e-9 * span
    gefunden: list[tuple[float, float]] = []
    # Rekursive Unterteilung bis die Tschebyscheff-Reihe ausreichend abgeklungen ist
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

def newton_raphson_tschebyschow_ntt(c: Sequence[int | float | str], e: Sequence[int], x0: int | float | str | None = None, stellen: int | None = None, puffer: int | None = None, max_iter: int = 100, ausgabe: bool | None = None) -> str:
    '''Newton-Raphson-Tschebyscheff-Verfahren (3. Ordnung) im exakten NTT/CRT-Festkommaformat.
    Args:
        c: Koeffizienten des Polynoms sum c_i * x^(e_i).
        e: Zugehörige ganzzahlige Exponenten.
        x0: Optionaler Startwert (bei None gilt ein einfacher Cauchy-Startwert).
        stellen: Gewünschte Nachkommastellen.
        puffer: Anzahl interner Schutzstellen.
        max_iter: Maximale Anzahl der Iterationen.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        str: Gefundene Nullstelle als Dezimal-String.
    '''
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
        # Korrekturterm 2. Ordnung: 0.5 * (f''(x) / f'(x)) * u^2
        u2 = ntt_crt_mult_festkomma(u, u, gesamt_stellen, ausgabe=False)
        num_k = ntt_crt_mult_festkomma(fppx, u2, gesamt_stellen, ausgabe=False) * EINS
        den_k = 2 * fpx
        if den_k < 0:
            num_k, den_k = -num_k, -den_k
        korrektur = _trunc_div(num_k, den_k)
        # Korrektur nur übernehmen, wenn sie gegenüber dem Newton-Schritt dämpfend bleibt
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

# Abschnitt 6: Flächenbilanz & Ramanujan-NRC
@dataclass
class Flächenbilanz:
    '''Ergebniscontainer für eine vorzeichengetrennte Flächenbilanz.
    Args:
        intervall: Integrationsintervall (a, b).
        nullstellen: Verwendete innere Nullstellen.
        teilintervalle: Liste aus (xl, xr, fläche, vorzeichen).
        positive_fläche: Summe aller positiven Teilflächen.
        negative_fläche: Summe aller negativen Teilflächen.
        netto_fläche: Summe aller Teilflächen mit Vorzeichen.
        gesamt_fläche: Summe aller Teilflächenbeträge.
        direktes_integral: Direktes Integral über [a, b] per Gewichtsvektor.
        bilanz_fehler: Absoluter Unterschied |netto_fläche - direktes_integral|.
    Returns:
        Flächenbilanz: Instanz des Ergebniscontainers.
    '''
    intervall: tuple[float, float]
    nullstellen: np.ndarray
    teilintervalle: list[tuple[float, float, float, str]]
    positive_fläche: float
    negative_fläche: float
    netto_fläche: float
    gesamt_fläche: float
    direktes_integral: float
    bilanz_fehler: float

def cheb_flächenbilanz(a_cheb: FloatSeq, a: float = -1.0, b: float = 1.0, rand_tol: float = 1e-9, nullstellen_vorgegeben: Optional[FloatSeq] = None, ausgabe: bool | None = None) -> Flächenbilanz:
    '''Berechnet die vorzeichengetrennte Flächenbilanz eines Tschebyscheff-Polynoms auf [a, b].
    Args:
        a_cheb: Koeffizienten des Tschebyscheff-Polynoms.
        a: Linke Intervallgrenze.
        b: Rechte Intervallgrenze.
        rand_tol: Relative Toleranz für innere Nullstellen nahe den Rändern.
        nullstellen_vorgegeben: Optional bereits bekannte Nullstellen.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        Flächenbilanz: Aufgeschlüsselte Flächenbilanz inkl. Bilanzfehler.
    '''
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

def cheb_flächenbilanz_funktion(f: Callable[[float], float], a: float, b: float, N: int = 32, ausgabe: bool | None = None) -> Flächenbilanz:
    '''Berechnet die Flächenbilanz einer beliebigen Funktion f auf [a, b].
    Args:
        f: Zu integrierende Funktion.
        a: Linke Intervallgrenze.
        b: Rechte Intervallgrenze.
        N: Anzahl der Tschebyscheff-Koeffizienten.
        ausgabe: Optionales Flag für Debug-Ausgaben.
    Returns:
        Flächenbilanz: Aufgeschlüsselte Flächenbilanz inkl. Nullstellen.
    '''
    c = cheb_analyse(f, a, b, N, ausgabe=False)
    roots = nullstellen_subdivision(f, a, b, ausgabe=False)
    return cheb_flächenbilanz(c, a=a, b=b, nullstellen_vorgegeben=roots, ausgabe=ausgabe)

def identity_transform() -> Transform1D:
    '''Erzeugt die Identitätsabbildung phi(t) = t.
    Args:
        Keine Parameter erforderlich.
    Returns:
        Transform1D: Identitätstransformation.
    '''
    return Transform1D(phi=lambda t: t, dphi=lambda t: 1.0, d2phi=lambda t: 0.0, inv_phi=lambda x: x)

def sinh_transform(scale: float = 1.0) -> Transform1D:
    '''Erzeugt die Kompressionsabbildung phi(t) = scale * sinh(t) für steile exponentielle Ränder.
    Args:
        scale: Positiver Skalierungsfaktor.
    Returns:
        Transform1D: Hyperbolische Transformation.
    '''
    if scale <= 0.0:
        raise ValueError("scale muss positiv sein.")
    return Transform1D(phi=lambda t: scale * math.sinh(t), dphi=lambda t: scale * math.cosh(t), d2phi=lambda t: scale * math.sinh(t), inv_phi=lambda x: math.asinh(x / scale))

def _transformierte_ableitungen(f: Callable[[float], float], df: Callable[[float], float], d2f: Callable[[float], float], t: float, tr: Transform1D) -> Tuple[float, float, float, float]:
    '''Berechnet (x, g(t), g'(t), g''(t)) für die verkettete Funktion g(t) = f(phi(t)).
    Args:
        f: Originalfunktion.
        df: Erste Ableitung von f.
        d2f: Zweite Ableitung von f.
        t: Aktueller transformierter Parameter.
        tr: Anzuwendende 1D-Transformation.
    Returns:
        Tuple[float, float, float, float]: Werte (x, g(t), g'(t), g''(t)).
    '''
    x = tr.phi(t)
    xp = tr.dphi(t)
    xpp = tr.d2phi(t)
    fx = f(x)
    dfx = df(x)
    d2fx = d2f(x)
    # Kettenregel für 1. und 2. Ableitung von g(t) = f(phi(t))
    return x, fx, dfx * xp, d2fx * (xp * xp) + dfx * xpp

def ramanujan_nrc_schritt(value: float, deriv1: float, deriv2: float, mode: str = "continued_fraction", alpha: float = 0.25, curve_guard: float = 50.0) -> Tuple[float, str]:
    '''Berechnet einen Ramanujan-stabilisierten NRC-Schritt delta mit t_neu = t - delta.
    Args:
        value: Funktionswert am aktuellen Punkt.
        deriv1: Erste Ableitung am aktuellen Punkt.
        deriv2: Zweite Ableitung am aktuellen Punkt.
        mode: Variante ("continued_fraction", "chebyshev" oder "pade_11").
        alpha: Kettenbruch-Parameter für mode="continued_fraction".
        curve_guard: Schwellenwert für |L_f|, ab dem auf Newton zurückgefallen wird.
    Returns:
        Tuple[float, str]: Schrittweite delta und tatsächlich genutzter Modus.
    '''
    if deriv1 == 0.0 or not math.isfinite(deriv1):
        raise ZeroDivisionError("Ableitung ist Null oder nicht endlich.")
    u = value / deriv1
    ratio_21 = deriv2 / deriv1
    lf = u * ratio_21
    # Krümmungsschutz verhindert überschießende Schritte bei stark gekrümmten Funktionen
    if not math.isfinite(lf) or abs(lf) > curve_guard:
        return u, "newton_fallback"
    if mode == "chebyshev":
        return u * (1.0 + 0.5 * lf), "chebyshev"
    if mode == "pade_11":
        denom = 1.0 - 0.5 * lf
        if abs(denom) < 1e-12:
            return u, "newton_fallback"
        return u / denom, "pade_11"
    if mode == "continued_fraction":
        inner = 1.0 + alpha * lf
        if abs(inner) < 1e-12:
            return u, "newton_fallback"
        denom = 1.0 - (0.5 * lf) / inner
        if abs(denom) < 1e-12:
            return u, "newton_fallback"
        return u / denom, "continued_fraction"
    raise ValueError(f"Unbekannter Modus: {mode}")

def löse_ramanujan_nrc(f: Callable[[float], float], df: Callable[[float], float], d2f: Callable[[float], float], x0: float, *, transform: Optional[Transform1D] = None, mode: str = "continued_fraction", alpha: float = 0.25, curve_guard: float = 50.0, gamma: float = 0.9, tol: float = 1e-12, max_iter: int = 50, polish_steps: int = 2) -> RootResult:
    '''Löst f(x) = 0 per Ramanujan-stabilisiertem NRC mit optionaler Variablentransformation.
    Args:
        f: Zielfunktion.
        df: Erste Ableitung von f.
        d2f: Zweite Ableitung von f.
        x0: Startwert für die Iteration.
        transform: Optionale Transformation (Standard: Identität).
        mode: Schrittvariante ("continued_fraction", "chebyshev" oder "pade_11").
        alpha: Parameter für den Kettenbruch-Modus.
        curve_guard: Schwellenwert für den Krümmungsschutz.
        gamma: Akzeptanzfaktor für die Residuumsdämpfung.
        tol: Konvergenztoleranz.
        max_iter: Maximale Anzahl an Hauptiterationen.
        polish_steps: Nachbearbeitungsschritte im Originalraum.
    Returns:
        RootResult: Ergebnis inkl. Historie und Konvergenzstatus.
    '''
    tr = transform if transform is not None else identity_transform()
    t = tr.inv_phi(x0)
    x = tr.phi(t)
    history = [x]
    fx = f(x)
    converged = abs(fx) <= tol
    it = 0
    while not converged and it < max_iter:
        it += 1
        x, gt, dgt, d2gt = _transformierte_ableitungen(f, df, d2f, t, tr)
        if abs(gt) <= tol:
            converged = True
            break
        try:
            delta, _ = ramanujan_nrc_schritt(gt, dgt, d2gt, mode=mode, alpha=alpha, curve_guard=curve_guard)
        except ZeroDivisionError:
            break
        # Dämpfung (Backtracking), falls der volle Schritt das Residuum nicht hinreichend senkt
        t_trial = t - delta
        x_trial = tr.phi(t_trial)
        fx_trial = f(x_trial)
        damping = 1.0
        guard_ok = math.isfinite(fx_trial) and abs(fx_trial) <= gamma * abs(gt)
        while not guard_ok and damping > 1e-6:
            damping *= 0.5
            t_trial = t - damping * delta
            x_trial = tr.phi(t_trial)
            fx_trial = f(x_trial)
            guard_ok = math.isfinite(fx_trial) and math.isfinite(gt) and (abs(fx_trial) <= abs(gt) or damping <= 1e-4)
        t = t_trial
        x = x_trial
        fx = fx_trial
        history.append(x)
        if abs(fx) <= tol or abs(damping * delta) <= tol * (1.0 + abs(t)):
            converged = True
            break
    # Nachpolieren direkt in der Originalkoordinate x
    for _ in range(polish_steps):
        fx = f(x)
        dfx = df(x)
        d2fx = d2f(x)
        if dfx == 0.0:
            break
        try:
            delta, _ = ramanujan_nrc_schritt(fx, dfx, d2fx, mode="chebyshev")
        except ZeroDivisionError:
            break
        x_next = x - delta
        history.append(x_next)
        if abs(x_next - x) <= tol * (1.0 + abs(x_next)):
            x = x_next
            break
        x = x_next
    fx = f(x)
    return RootResult(root=x, iterations=it, converged=abs(fx) <= tol * 10.0 or converged, residual=abs(fx), history=history)

def cheb_fit_und_integrieren(t: FloatSeq, y: FloatSeq, deg: int = 64, *, ausgabe: bool = False) -> tuple[np.ndarray, float, float]:
    '''Fittet y(t) per Tschebyscheff-Vandermonde-Ausgleich und integriert exakt über [t[0], t[-1]].
    Args:
        t: Eindimensionale Zeit-/Stützstellen.
        y: Zugehörige Funktionswerte.
        deg: Maximaler Polynomgrad des Fits.
        ausgabe: True gibt das Ergebnis kurz auf stdout aus.
    Returns:
        tuple[np.ndarray, float, float]: Tupel (a_cheb, integral_t, mean_y).
    '''
    t_arr = np.asarray(t, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if t_arr.ndim != 1 or y_arr.ndim != 1 or t_arr.shape != y_arr.shape:
        raise ValueError("t und y müssen eindimensionale Arrays gleicher Länge sein.")
    if t_arr.size < 2:
        raise ValueError("t muss mindestens zwei Abtastpunkte enthalten.")
    if deg < 0:
        raise ValueError("deg muss >= 0 sein.")
    t0, t1 = float(t_arr[0]), float(t_arr[-1])
    span = t1 - t0
    if span == 0.0 or not np.isfinite(span):
        raise ValueError("Zeitintervall [t[0], t[-1]] ist ungültig.")
    x_samples = 2.0 * (t_arr - t0) / span - 1.0
    eff_deg = min(int(deg), t_arr.size - 1)
    V = np.polynomial.chebyshev.chebvander(x_samples, eff_deg)
    a_cheb, *_ = np.linalg.lstsq(V, y_arr, rcond=None)
    # Direkte O(N)-Integration vermeidet teure Eigenwertzerlegung der Colleague-Matrix
    integral_t = 0.5 * span * integrate_chebyshev_coeffs(a_cheb, -1.0, 1.0)
    mean_y = integral_t / span
    if ausgabe:
        print(f"[cheb_fit_und_integrieren] [{t0}, {t1}], grad={eff_deg} -> integral={integral_t:.10g}, mittel={mean_y:.10g}")
    return a_cheb, integral_t, mean_y

# Abschnitt 7: Newton-, Halley-, NRC-, Sekanten-, Brent-, System- & LM-Solver
@dataclass
class SolverReport:
    '''Audit-fähiges Ergebnis einer 1D-Nullstellensuche.
    Args:
        root: Gefundene Nullstelle.
        converged: Konvergenzstatus.
        iterations: Anzahl durchgeführter Iterationen.
        func_evals: Anzahl der Funktionsauswertungen.
        residual: Betrag des Restwerts |f(root)|.
        step_size: Größe des letzten Schrittes.
        method: Name des verwendeten Verfahrens.
        message: Statusmeldung.
        history: Historie der Iterierten.
    Returns:
        SolverReport: Instanz des Ergebnisreports.
    '''
    root: float
    converged: bool
    iterations: int
    func_evals: int
    residual: float
    step_size: float
    method: str
    message: str = ""
    history: List[float] = field(default_factory=list)

@dataclass
class FitReport:
    '''Ergebnis einer nichtlinearen Ausgleichsrechnung (Gauss-Newton / Levenberg-Marquardt).
    Args:
        params: Geschätzter Parametervektor.
        u_params: Standardunsicherheiten aus der Diagonale der Kovarianzmatrix.
        cov: Geschätzte Kovarianzmatrix der Parameter.
        residuals: Residuenvektor am Optimum.
        rmse: Wurzel des mittleren quadratischen Fehlers.
        r_squared: Bestimmtheitsmaß R^2 (NaN, falls kein y_ref übergeben wurde).
        cond_jacobian: Konditionszahl der Jacobi-Matrix.
        iterations: Anzahl durchgeführter Iterationen.
        converged: Konvergenzstatus.
        method: Name des Optimierungsverfahrens.
        message: Statusmeldung.
    Returns:
        FitReport: Instanz des Fit-Reports.
    '''
    params: np.ndarray
    u_params: np.ndarray
    cov: np.ndarray
    residuals: np.ndarray
    rmse: float
    r_squared: float
    cond_jacobian: float
    iterations: int
    converged: bool
    method: str
    message: str = ""

def _safe_eval(fn: Callable[[float], float], x: float) -> Optional[float]:
    '''Wertet fn(x) geschützt gegen Domain-, Überlauf- und Divisionsfehler aus.
    Args:
        fn: Auszuwertende Skalarfunktion.
        x: Auswertungspunkt.
    Returns:
        Optional[float]: Endlicher Funktionswert oder None bei Fehler.
    '''
    try:
        val = float(fn(x))
        return val if math.isfinite(val) else None
    except (OverflowError, ValueError, ZeroDivisionError):
        return None

def bisection_1d(f: Callable[[float], float], a: float, b: float, tol: float = 1e-12, max_iter: int = 200) -> SolverReport:
    '''Garantiertes Intervallhalbierungsverfahren mit Vorzeichenwechsel-Zertifikat.
    Args:
        f: Kontinuierliche Skalarfunktion.
        a: Linke Intervallgrenze.
        b: Rechte Intervallgrenze.
        tol: Toleranz für Residuum und halbe Intervallbreite.
        max_iter: Maximale Anzahl an Iterationen.
    Returns:
        SolverReport: Ergebnisbericht der Bisektion.
    '''
    fa = _safe_eval(f, a)
    fb = _safe_eval(f, b)
    evals = 2
    if fa is None or fb is None:
        return SolverReport(float("nan"), False, 0, evals, float("inf"), float("inf"), "bisection", "Nicht-endliche Startwerte.")
    if fa == 0.0:
        return SolverReport(a, True, 0, evals, 0.0, 0.0, "bisection", "Exakte Grenze a.", [a])
    if fb == 0.0:
        return SolverReport(b, True, 0, evals, 0.0, 0.0, "bisection", "Exakte Grenze b.", [b])
    if fa * fb > 0.0:
        return SolverReport(float("nan"), False, 0, evals, float("inf"), float("inf"), "bisection", "Kein Vorzeichenwechsel auf [a, b].")
    lo, hi = float(a), float(b)
    flo = fa
    history: List[float] = []
    mid = 0.5 * (lo + hi)
    fmid = 0.0
    for it in range(1, max_iter + 1):
        mid = 0.5 * (lo + hi)
        fmid_opt = _safe_eval(f, mid)
        evals += 1
        if fmid_opt is None:
            return SolverReport(mid, False, it, evals, float("inf"), abs(hi - lo), "bisection", "Funktionsfehler am Mittelpunkt.", history)
        fmid = fmid_opt
        history.append(mid)
        step = 0.5 * abs(hi - lo)
        if abs(fmid) <= tol or step <= tol * (1.0 + abs(mid)):
            return SolverReport(mid, True, it, evals, abs(fmid), step, "bisection", "Konvergiert.", history)
        if flo * fmid < 0.0:
            hi = mid
        else:
            lo, flo = mid, fmid
    return SolverReport(mid, False, max_iter, evals, abs(fmid), 0.5 * abs(hi - lo), "bisection", "max_iter erreicht.", history)

def brent_1d(f: Callable[[float], float], a: float, b: float, tol: float = 1e-12, max_iter: int = 100) -> SolverReport:
    '''Brent-Dekker-Verfahren (superlinear mit garantierter Intervallkonvergenz auf [a, b]).
    Args:
        f: Zu lösende Skalarfunktion.
        a: Linke Intervallgrenze.
        b: Rechte Intervallgrenze.
        tol: Toleranz für Residuum und Intervallbreite.
        max_iter: Maximale Anzahl an Iterationen.
    Returns:
        SolverReport: Ergebnisbericht des Brent-Verfahrens.
    '''
    fa = _safe_eval(f, a)
    fb = _safe_eval(f, b)
    evals = 2
    if fa is None or fb is None:
        return SolverReport(float("nan"), False, 0, evals, float("inf"), float("inf"), "brent", "Nicht-endliche Startwerte.")
    if fa == 0.0:
        return SolverReport(a, True, 0, evals, 0.0, 0.0, "brent", "Exakte Grenze a.", [a])
    if fb == 0.0:
        return SolverReport(b, True, 0, evals, 0.0, 0.0, "brent", "Exakte Grenze b.", [b])
    if fa * fb > 0.0:
        return SolverReport(float("nan"), False, 0, evals, float("inf"), float("inf"), "brent", "Kein Vorzeichenwechsel auf [a, b].")
    if abs(fa) < abs(fb):
        a, b = b, a
        fa, fb = fb, fa
    c, fc = a, fa
    d = b - a
    mflag = True
    history = [b]
    eps_m = np.finfo(float).eps
    for it in range(1, max_iter + 1):
        if abs(fb) <= tol or abs(b - a) <= max(tol, 4.0 * eps_m * abs(b)):
            return SolverReport(b, True, it - 1, evals, abs(fb), abs(b - a), "brent", "Konvergiert.", history)
        if fa != fc and fb != fc:
            # Inverse quadratische Interpolation bei drei verschiedenen Funktionswerten
            s = a * fb * fc / ((fa - fb) * (fa - fc)) + b * fa * fc / ((fb - fa) * (fb - fc)) + c * fa * fb / ((fc - fa) * (fc - fb))
        else:
            # Sekantenschritt als schneller Ersatz
            s = b - fb * (b - a) / (fb - fa)
        lo_bound = (3.0 * a + b) * 0.25
        hi_bound = b
        cond1 = not (min(lo_bound, hi_bound) <= s <= max(lo_bound, hi_bound))
        cond2 = mflag and abs(s - b) >= 0.5 * abs(b - c)
        cond3 = (not mflag) and abs(s - b) >= 0.5 * abs(c - d)
        cond4 = mflag and abs(b - c) < tol
        cond5 = (not mflag) and abs(c - d) < tol
        if (not math.isfinite(s)) or cond1 or cond2 or cond3 or cond4 or cond5:
            s = 0.5 * (a + b)  # Sicherheits-Fallback auf Bisektion
            mflag = True
        else:
            mflag = False
        fs = _safe_eval(f, s)
        evals += 1
        if fs is None:
            return SolverReport(b, False, it, evals, abs(fb), abs(b - a), "brent", "Funktionsfehler im Schritt.", history)
        d, c, fc = c, b, fb
        if fa * fs < 0.0:
            b, fb = s, fs
        else:
            a, fa = s, fs
        if abs(fa) < abs(fb):
            a, b = b, a
            fa, fb = fb, fa
        history.append(b)
    return SolverReport(b, False, max_iter, evals, abs(fb), abs(b - a), "brent", "max_iter erreicht.", history)

def newton_1d(f: Callable[[float], float], df: Callable[[float], float], x0: float, tol: float = 1e-12, rtol: float = 1e-12, max_iter: int = 100, bracket: Optional[Tuple[float, float]] = None, damping: bool = True) -> SolverReport:
    '''Gedämpftes Newton-Raphson-Verfahren mit optionalem Intervall-Schutz (Bisektion).
    Args:
        f: Zielfunktion.
        df: Erste Ableitung von f.
        x0: Startwert.
        tol: Absolute Konvergenztoleranz.
        rtol: Relative Schrittweitentoleranz.
        max_iter: Maximale Anzahl an Iterationen.
        bracket: Optionales Einschlussintervall (a, b) mit Vorzeichenwechsel.
        damping: True aktiviert Backtracking-Dämpfung.
    Returns:
        SolverReport: Ergebnisbericht des Newton-Verfahrens.
    '''
    x = float(x0)
    lo = hi = flo = None
    evals = 0
    if bracket is not None:
        lo, hi = float(bracket[0]), float(bracket[1])
        flo = _safe_eval(f, lo)
        fhi = _safe_eval(f, hi)
        evals += 2
        if flo is None or fhi is None or flo * fhi > 0.0:
            raise ValueError("bracket muss einen gültigen Vorzeichenwechsel einschließen.")
        if not (lo <= x <= hi):
            x = 0.5 * (lo + hi)
    fx = _safe_eval(f, x)
    evals += 1
    if fx is None:
        return SolverReport(x, False, 0, evals, float("inf"), float("inf"), "newton_1d", "Startwert ungültig.")
    history = [x]
    step = abs(fx)
    for it in range(1, max_iter + 1):
        if abs(fx) <= tol:
            return SolverReport(x, True, it - 1, evals, abs(fx), step, "newton_1d", "Konvergiert.", history)
        if lo is not None and hi is not None and flo is not None:
            if flo * fx < 0.0:
                hi = x
            else:
                lo, flo = x, fx
        dfx = _safe_eval(df, x)
        evals += 1
        use_bisect = dfx is None or abs(dfx) < 1e-15
        x_next: Optional[float] = None
        f_next: Optional[float] = None
        if not use_bisect and dfx is not None:
            delta = fx / dfx
            alpha = 1.0
            max_ls = 20 if damping else 1
            for _ in range(max_ls):
                cand = x - alpha * delta
                if lo is not None and hi is not None and not (lo < cand < hi):
                    alpha *= 0.5
                    continue
                fc = _safe_eval(f, cand)
                evals += 1
                if fc is not None and ((not damping) or abs(fc) < abs(fx) or alpha < 1e-4):
                    x_next, f_next = cand, fc
                    break
                alpha *= 0.5
        if x_next is None or f_next is None:
            if lo is not None and hi is not None:
                cand = 0.5 * (lo + hi)
                fc = _safe_eval(f, cand)
                evals += 1
                if fc is None:
                    return SolverReport(x, False, it, evals, abs(fx), step, "newton_1d", "Bisektions-Fallback fehlgeschlagen.", history)
                x_next, f_next = cand, fc
            else:
                return SolverReport(x, False, it, evals, abs(fx), step, "newton_1d", "Ableitung/Backtracking fehlgeschlagen.", history)
        step = abs(x_next - x)
        x, fx = x_next, f_next
        history.append(x)
        if abs(fx) <= tol or step <= max(tol, rtol * (1.0 + abs(x))):
            return SolverReport(x, True, it, evals, abs(fx), step, "newton_1d", "Konvergiert.", history)
    return SolverReport(x, False, max_iter, evals, abs(fx), step, "newton_1d", "max_iter erreicht.", history)

def halley_1d(f: Callable[[float], float], df: Callable[[float], float], d2f: Callable[[float], float], x0: float, tol: float = 1e-12, max_iter: int = 100, bracket: Optional[Tuple[float, float]] = None) -> SolverReport:
    '''Halley-Verfahren (kubische Konvergenz, Padé-[1/1]-stabilisiert) via nrc_1d.
    Args:
        f: Zielfunktion.
        df: Erste Ableitung von f.
        d2f: Zweite Ableitung von f.
        x0: Startwert.
        tol: Konvergenztoleranz.
        max_iter: Maximale Anzahl an Iterationen.
        bracket: Optionales Einschlussintervall (a, b).
    Returns:
        SolverReport: Ergebnisbericht des Halley-Verfahrens.
    '''
    return nrc_1d(f, df, d2f, x0, mode="pade_11", tol=tol, max_iter=max_iter, bracket=bracket)

def nrc_1d(f: Callable[[float], float], df: Callable[[float], float], d2f: Callable[[float], float], x0: float, mode: str = "continued_fraction", alpha_cf: float = 0.25, curve_guard: float = 50.0, tol: float = 1e-12, max_iter: int = 100, bracket: Optional[Tuple[float, float]] = None) -> SolverReport:
    '''Überlauf-sicheres Newton-Raphson-Tschebyscheff-Verfahren mit optionalem Intervall-Schutz.
    Args:
        f: Zielfunktion.
        df: Erste Ableitung von f.
        d2f: Zweite Ableitung von f.
        x0: Startwert.
        mode: Variante ("chebyshev", "pade_11" als Halley-Äquivalent oder "continued_fraction").
        alpha_cf: Kettenbruch-Parameter für mode="continued_fraction".
        curve_guard: Schwellenwert für den Krümmungsschutz.
        tol: Konvergenztoleranz.
        max_iter: Maximale Anzahl an Iterationen.
        bracket: Optionales Einschlussintervall (a, b) mit Vorzeichenwechsel.
    Returns:
        SolverReport: Ergebnisbericht des NRC-Verfahrens.
    '''
    if mode not in ("chebyshev", "pade_11", "continued_fraction"):
        raise ValueError(f"Unbekannter Modus: {mode}")
    x = float(x0)
    lo = hi = flo = None
    evals = 0
    if bracket is not None:
        lo, hi = float(bracket[0]), float(bracket[1])
        flo = _safe_eval(f, lo)
        fhi = _safe_eval(f, hi)
        evals += 2
        if flo is None or fhi is None or flo * fhi > 0.0:
            raise ValueError("bracket muss einen gültigen Vorzeichenwechsel einschließen.")
        if not (lo <= x <= hi):
            x = 0.5 * (lo + hi)
    fx = _safe_eval(f, x)
    evals += 1
    if fx is None:
        return SolverReport(x, False, 0, evals, float("inf"), float("inf"), f"nrc_{mode}", "Startwert ungültig.")
    history = [x]
    step = abs(fx)
    for it in range(1, max_iter + 1):
        if abs(fx) <= tol:
            return SolverReport(x, True, it - 1, evals, abs(fx), step, f"nrc_{mode}", "Konvergiert.", history)
        if lo is not None and hi is not None and flo is not None:
            if flo * fx < 0.0:
                hi = x
            else:
                lo, flo = x, fx
        dfx = _safe_eval(df, x)
        d2fx = _safe_eval(d2f, x)
        evals += 2
        delta: Optional[float] = None
        if dfx is not None and abs(dfx) >= 1e-15:
            # Zentrale Wiederverwendung von ramanujan_nrc_schritt vermeidet doppelte Schrittformeln
            if d2fx is None:
                delta = fx / dfx
            else:
                delta, _ = ramanujan_nrc_schritt(fx, dfx, d2fx, mode=mode, alpha=alpha_cf, curve_guard=curve_guard)
        x_next: Optional[float] = None
        f_next: Optional[float] = None
        if delta is not None and math.isfinite(delta):
            damp = 1.0
            for _ in range(25):
                cand = x - damp * delta
                if lo is not None and hi is not None and not (lo < cand < hi):
                    damp *= 0.5
                    continue
                fc = _safe_eval(f, cand)
                evals += 1
                if fc is not None and (abs(fc) < abs(fx) or damp <= 1e-6):
                    x_next, f_next = cand, fc
                    break
                damp *= 0.5
        if x_next is None or f_next is None:
            if lo is not None and hi is not None:
                cand = 0.5 * (lo + hi)
                fc = _safe_eval(f, cand)
                evals += 1
                if fc is None:
                    return SolverReport(x, False, it, evals, abs(fx), step, f"nrc_{mode}", "Fallback fehlgeschlagen.", history)
                x_next, f_next = cand, fc
            else:
                return SolverReport(x, False, it, evals, abs(fx), step, f"nrc_{mode}", "Schritt fehlgeschlagen.", history)
        step = abs(x_next - x)
        x, fx = x_next, f_next
        history.append(x)
        if abs(fx) <= tol or step <= tol * (1.0 + abs(x)):
            return SolverReport(x, True, it, evals, abs(fx), step, f"nrc_{mode}", "Konvergiert.", history)
    return SolverReport(x, False, max_iter, evals, abs(fx), step, f"nrc_{mode}", "max_iter erreicht.", history)

def secant_1d(f: Callable[[float], float], x0: float, x1: float, tol: float = 1e-12, max_iter: int = 100) -> SolverReport:
    '''Ableitungsfreies Sekantenverfahren zur Nullstellensuche.
    Args:
        f: Zielfunktion.
        x0: Erster Startwert.
        x1: Zweiter Startwert.
        tol: Konvergenztoleranz.
        max_iter: Maximale Anzahl an Iterationen.
    Returns:
        SolverReport: Ergebnisbericht des Sekantenverfahrens.
    '''
    f0 = _safe_eval(f, x0)
    f1 = _safe_eval(f, x1)
    evals = 2
    if f0 is None or f1 is None:
        return SolverReport(float("nan"), False, 0, evals, float("inf"), float("inf"), "secant", "Nicht-endliche Startwerte.")
    history = [float(x0), float(x1)]
    step = abs(x1 - x0)
    for it in range(1, max_iter + 1):
        if abs(f1) <= tol:
            return SolverReport(x1, True, it - 1, evals, abs(f1), step, "secant", "Konvergiert.", history)
        denom = f1 - f0
        if abs(denom) < 1e-15:
            return SolverReport(x1, False, it, evals, abs(f1), step, "secant", "Sekanten-Nenner nahe Null.", history)
        x2 = x1 - f1 * (x1 - x0) / denom
        f2 = _safe_eval(f, x2)
        evals += 1
        if f2 is None:
            return SolverReport(x1, False, it, evals, abs(f1), step, "secant", "Funktionsfehler.", history)
        step = abs(x2 - x1)
        x0, f0, x1, f1 = x1, f1, x2, f2
        history.append(x1)
        if abs(f1) <= tol or step <= tol * (1.0 + abs(x1)):
            return SolverReport(x1, True, it, evals, abs(f1), step, "secant", "Konvergiert.", history)
    return SolverReport(x1, False, max_iter, evals, abs(f1), step, "secant", "max_iter erreicht.", history)

def _fd_step(x: float, step: float = 0.0, rel_step: float = 1e-7) -> float:
    '''Berechnet eine skalierte, positive Schrittweite für zentrale finite Differenzen.
    Args:
        x: Auswertungspunkt der betrachteten Komponente.
        step: Optionale feste Schrittweite (hat Vorrang, falls > 0 und endlich).
        rel_step: Relative Schrittweite bezogen auf max(1.0, |x|).
    Returns:
        float: Positive, endliche Schrittweite h.
    '''
    if step > 0.0 and math.isfinite(step):
        return float(step)
    eff_rel = abs(float(rel_step)) if (rel_step != 0.0 and math.isfinite(rel_step)) else 1e-7
    return max(eff_rel * max(1.0, abs(float(x))), 1e-12)

def _numeric_jacobian(fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, rel_step: float = 1e-7) -> np.ndarray:
    '''Berechnet die Jacobi-Matrix J[i, j] = dF_i / dx_j per zentralen Differenzen.
    Args:
        fn: Vektorwertige Funktion.
        x: Auswertungspunkt als 1D-Array.
        rel_step: Relative Schrittweite für die Differenzbildung.
    Returns:
        np.ndarray: Approximierte Jacobi-Matrix der Form (m, n).
    '''
    f0 = np.asarray(fn(x), dtype=float)
    m, n = f0.size, x.size
    jac = np.zeros((m, n), dtype=float)
    for j in range(n):
        h = _fd_step(float(x[j]), 0.0, rel_step=float(rel_step))
        xp = x.copy()
        xm = x.copy()
        xp[j] += h
        xm[j] -= h
        jac[:, j] = (np.asarray(fn(xp), dtype=float) - np.asarray(fn(xm), dtype=float)) / (2.0 * h)
    return jac

def newton_system(F: Callable[[np.ndarray], np.ndarray], x0: FloatSeq, J: Optional[Callable[[np.ndarray], np.ndarray]] = None, tol: float = 1e-12, max_iter: int = 100, line_search: bool = True) -> Dict[str, Union[np.ndarray, float, int, bool, str]]:
    '''Mehrdimensionales Newton-Verfahren für F(x) = 0 mit Armijo-Backtracking.
    Args:
        F: Vektorwertiges Gleichungssystem F(x) = 0.
        x0: Startvektor.
        J: Optionale analytische Jacobi-Matrix-Funktion (bei None numerisch).
        tol: Konvergenztoleranz auf ||F(x)|| und Schrittnorm.
        max_iter: Maximale Anzahl an Iterationen.
        line_search: True aktiviert Armijo-Schrittweitensteuerung.
    Returns:
        Dict[str, Union[np.ndarray, float, int, bool, str]]: Ergebnisdict inkl. x, Residuum und Kondition.
    '''
    x = np.asarray(x0, dtype=float).copy()
    fx = np.asarray(F(x), dtype=float)
    if fx.size != x.size:
        raise ValueError("Newton-System erfordert dim(F) == dim(x).")
    norm_f = float(np.linalg.norm(fx))
    cond_j = float("nan")
    for it in range(1, max_iter + 1):
        if norm_f <= tol:
            return {"x": x, "converged": True, "iterations": it - 1, "residual": norm_f, "cond_j": cond_j, "message": "Konvergiert."}
        jac = np.asarray(J(x), dtype=float) if J is not None else _numeric_jacobian(F, x)
        cond_j = float(np.linalg.cond(jac))
        try:
            dx = np.linalg.solve(jac, -fx)
        except np.linalg.LinAlgError:
            dx, *_ = np.linalg.lstsq(jac, -fx, rcond=None)
        if not np.all(np.isfinite(dx)):
            return {"x": x, "converged": False, "iterations": it, "residual": norm_f, "cond_j": cond_j, "message": "Ungültiger Newton-Schritt."}
        alpha = 1.0
        accepted = False
        max_ls = 20 if line_search else 1
        for _ in range(max_ls):
            cand = x + alpha * dx
            try:
                fc = np.asarray(F(cand), dtype=float)
                nc = float(np.linalg.norm(fc))
            except (OverflowError, ValueError):
                nc = math.inf
                fc = fx
            if math.isfinite(nc) and ((not line_search) or nc < (1.0 - 1e-4 * alpha) * norm_f or alpha < 1e-5):
                x, fx, norm_f = cand, fc, nc
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return {"x": x, "converged": False, "iterations": it, "residual": norm_f, "cond_j": cond_j, "message": "Line-Search abgebrochen."}
        if norm_f <= tol or float(np.linalg.norm(alpha * dx)) <= tol * (1.0 + float(np.linalg.norm(x))):
            return {"x": x, "converged": True, "iterations": it, "residual": norm_f, "cond_j": cond_j, "message": "Konvergiert."}
    return {"x": x, "converged": False, "iterations": max_iter, "residual": norm_f, "cond_j": cond_j, "message": "max_iter erreicht."}

def gauss_newton_fit(residual_fn: Callable[[np.ndarray], np.ndarray], theta0: FloatSeq, jac_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None, bounds: Optional[Tuple[FloatSeq, FloatSeq]] = None, tol: float = 1e-10, max_iter: int = 120, lambda_init: float = 1e-3, y_ref: Optional[FloatSeq] = None) -> FitReport:
    '''Levenberg-Marquardt-/Gauss-Newton-Ausgleichsrechnung inkl. Kovarianzmatrix.
    Args:
        residual_fn: Residuenfunktion r(theta).
        theta0: Startparameter.
        jac_fn: Optionale analytische Jacobi-Funktion (bei None numerisch).
        bounds: Optionale Schranken (untere, obere).
        tol: Konvergenztoleranz für Gradient, Parameteränderung und Kosten.
        max_iter: Maximale Anzahl äußerer Iterationen.
        lambda_init: Startwert des Levenberg-Marquardt-Dämpfungsparameters.
        y_ref: Optionale Referenzmesswerte zur Berechnung von R^2.
    Returns:
        FitReport: Geschätzte Parameter, Unsicherheiten, Kovarianz und Gütemaße.
    '''
    theta = np.asarray(theta0, dtype=float).copy()
    p = theta.size
    lo = np.asarray(bounds[0], dtype=float) if bounds is not None else np.full(p, -np.inf)
    hi = np.asarray(bounds[1], dtype=float) if bounds is not None else np.full(p, np.inf)
    theta = np.clip(theta, lo, hi)
    r = np.asarray(residual_fn(theta), dtype=float)
    m = r.size
    cost = 0.5 * float(np.dot(r, r))
    lam = float(lambda_init)
    converged = False
    msg = "max_iter erreicht."
    it = 0
    for it in range(1, max_iter + 1):
        jac = np.asarray(jac_fn(theta), dtype=float) if jac_fn is not None else _numeric_jacobian(residual_fn, theta)
        jtj = jac.T @ jac
        grad = jac.T @ r
        if float(np.linalg.norm(grad, ord=np.inf)) <= tol:
            converged = True
            msg = "Gradienten-Konvergenz."
            break
        diag = np.maximum(np.diag(jtj), 1e-12)
        accepted = False
        # Innere Levenberg-Marquardt-Dämpfungsschleife
        for _ in range(25):
            a_mat = jtj + lam * np.diag(diag)
            try:
                step = np.linalg.solve(a_mat, -grad)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            cand = np.clip(theta + step, lo, hi)
            try:
                r_cand = np.asarray(residual_fn(cand), dtype=float)
                cost_cand = 0.5 * float(np.dot(r_cand, r_cand))
            except (OverflowError, ValueError):
                cost_cand = math.inf
                r_cand = r
            if math.isfinite(cost_cand) and cost_cand < cost:
                rel_red = (cost - cost_cand) / max(cost, 1e-30)
                step_norm = float(np.linalg.norm(cand - theta))
                theta, r, cost = cand, r_cand, cost_cand
                lam = max(lam * 0.3, 1e-15)
                accepted = True
                if rel_red <= tol * tol or step_norm <= tol * (1.0 + float(np.linalg.norm(theta))):
                    converged = True
                    msg = "Parameter-/Kosten-Konvergenz."
                break
            lam = min(lam * 5.0, 1e15)
        if converged:
            break
        if not accepted:
            converged = float(np.linalg.norm(grad)) <= math.sqrt(tol)
            msg = "Keine weitere Verbesserung (LM-Stagnation)."
            break
    # Kovarianzschätzung über Pseudoinverse der Normalengleichungsmatrix
    jac_final = np.asarray(jac_fn(theta), dtype=float) if jac_fn is not None else _numeric_jacobian(residual_fn, theta)
    cond_j = float(np.linalg.cond(jac_final))
    dof = max(m - p, 1)
    s2 = float(np.dot(r, r)) / dof
    try:
        cov = s2 * np.linalg.pinv(jac_final.T @ jac_final)
    except np.linalg.LinAlgError:
        cov = np.full((p, p), np.nan)
    u_params = np.sqrt(np.maximum(np.diag(cov), 0.0))
    rmse = math.sqrt(float(np.mean(r * r)))
    if y_ref is not None:
        yr = np.asarray(y_ref, dtype=float)
        ss_tot = float(np.sum((yr - np.mean(yr)) ** 2))
        r2 = 1.0 - float(np.dot(r, r)) / ss_tot if ss_tot > 0.0 else 1.0
    else:
        r2 = float("nan")
    return FitReport(params=theta, u_params=u_params, cov=cov, residuals=r, rmse=rmse, r_squared=r2, cond_jacobian=cond_j, iterations=it, converged=converged, method="levenberg_marquardt", message=msg)

def verify_root_certificate(f: Callable[[float], float], root: float, eps: float = 1e-9) -> Dict[str, Union[float, bool]]:
    '''Prüft eine Nullstelle lokal anhand von Residuum und Vorzeichenwechsel auf [root-eps, root+eps].
    Args:
        f: Geprüfte Skalarfunktion.
        root: Zu verifizierende Nullstelle.
        eps: Halbe Breite des Prüffensters.
    Returns:
        Dict[str, Union[float, bool]]: Prüfzertifikat inkl. Vorzeichenwechsel-Flag.
    '''
    fr = _safe_eval(f, root)
    fl = _safe_eval(f, root - eps)
    fh = _safe_eval(f, root + eps)
    sign_change = fl is not None and fh is not None and fl * fh <= 0.0
    return {"root": float(root), "f_root": float(fr) if fr is not None else float("nan"), "bracket_lo": float(root - eps), "bracket_hi": float(root + eps), "sign_change": bool(sign_change)}

# Abschnitt 8: Numerische Integration & Quadratur
@dataclass
class IntegrationResult:
    '''Ergebnis einer numerischen Integration inkl. Fehlerindikator.
    Args:
        value: Berechneter Integralwert.
        error_estimate: Geschätzter Diskretisierungsfehler (NaN falls nicht verfügbar).
        method: Name der Quadraturmethode.
        n_points: Anzahl verwendeter Stützstellen.
        domain: Integrationsintervall (a, b).
        warnings: Optionale Warnhinweise.
    Returns:
        IntegrationResult: Instanz des Integrationsergebnisses.
    '''
    value: float
    error_estimate: float
    method: str
    n_points: int
    domain: Tuple[float, float]
    warnings: List[str] = field(default_factory=list)

def _check_xy(t: FloatSeq, y: FloatSeq) -> Tuple[np.ndarray, np.ndarray]:
    '''Validiert eindimensionale Stützstellen- und Wertevektoren für die Integration.
    Args:
        t: Streng monoton steigende Stützstellen.
        y: Zugehörige Funktionswerte.
    Returns:
        Tuple[np.ndarray, np.ndarray]: Geprüfte 1D-float64-Arrays (ta, ya).
    '''
    ta = np.asarray(t, dtype=float)
    ya = np.asarray(y, dtype=float)
    if ta.ndim != 1 or ya.ndim != 1 or ta.shape != ya.shape or ta.size < 2:
        raise ValueError("t und y müssen 1D-Arrays gleicher Länge (>= 2) sein.")
    if not (np.all(np.isfinite(ta)) and np.all(np.isfinite(ya))):
        raise ValueError("t und y dürfen keine NaN/Inf enthalten.")
    if np.any(np.diff(ta) <= 0.0):
        raise ValueError("t muss streng monoton steigend sein.")
    return ta, ya

def integrate_riemann(t: FloatSeq, y: FloatSeq, rule: str = "midpoint") -> IntegrationResult:
    '''Berechnet eine Riemann-Summe (left, right oder midpoint) für beliebige Stützstellen.
    Args:
        t: Streng monoton steigende Stützstellen.
        y: Zugehörige Funktionswerte.
        rule: Auswahlregel ("left", "right" oder "midpoint"; auf diskreten Punkten entspricht "midpoint" der Trapezregel).
    Returns:
        IntegrationResult: Integralwert und Metadaten.
    '''
    ta, ya = _check_xy(t, y)
    dt = np.diff(ta)
    if rule == "left":
        val = float(np.sum(ya[:-1] * dt))
    elif rule == "right":
        val = float(np.sum(ya[1:] * dt))
    elif rule == "midpoint":
        # Ohne Funktions-Callback entspricht der lineare Mittelwert der Randpunkte der Trapezregel
        val = float(np.sum(0.5 * (ya[:-1] + ya[1:]) * dt))
    else:
        raise ValueError("rule muss 'left', 'right' oder 'midpoint' sein.")
    return IntegrationResult(val, float("nan"), f"riemann_{rule}", int(ta.size), (float(ta[0]), float(ta[-1])))

def integrate_trapezoid(t: FloatSeq, y: FloatSeq) -> IntegrationResult:
    '''Zusammengesetzte Trapezregel (exakt auch für nicht-äquidistante Stützstellen).
    Args:
        t: Streng monoton steigende Stützstellen.
        y: Zugehörige Funktionswerte.
    Returns:
        IntegrationResult: Integralwert und Metadaten.
    '''
    ta, ya = _check_xy(t, y)
    dt = np.diff(ta)
    val = float(np.sum(0.5 * (ya[:-1] + ya[1:]) * dt))
    return IntegrationResult(val, float("nan"), "trapezoid", int(ta.size), (float(ta[0]), float(ta[-1])))

def cumulative_trapezoid(t: FloatSeq, y: FloatSeq, initial: float = 0.0) -> np.ndarray:
    '''Berechnet das kumulative Trapezintegral E(t) = initial + int_{t0}^t y(tau) dtau.
    Args:
        t: Streng monoton steigende Stützstellen.
        y: Zugehörige Funktionswerte.
        initial: Startwert am linken Rand t[0].
    Returns:
        np.ndarray: Verlauf des kumulativen Integrals gleicher Länge wie t.
    '''
    ta, ya = _check_xy(t, y)
    dt = np.diff(ta)
    out = np.empty_like(ta)
    out[0] = float(initial)
    out[1:] = out[0] + np.cumsum(0.5 * (ya[:-1] + ya[1:]) * dt)
    return out

def integrate_simpson(t: FloatSeq, y: FloatSeq, uniform_rtol: float = 1e-4) -> IntegrationResult:
    '''Zusammengesetzte Simpson-Regel für äquidistante und nicht-äquidistante Raster.
    Args:
        t: Streng monoton steigende Stützstellen.
        y: Zugehörige Funktionswerte.
        uniform_rtol: Relative Toleranz zur Erkennung äquidistanter Schrittweiten.
    Returns:
        IntegrationResult: Integralwert inkl. Abstand zur Trapezregel als Fehlerindikator.
    '''
    ta, ya = _check_xy(t, y)
    n = ta.size
    warnings: List[str] = []
    if n == 2:
        res = integrate_trapezoid(ta, ya)
        res.warnings.append("Nur 2 Punkte: Fallback auf Trapezregel.")
        return res
    dt = np.diff(ta)
    dt_med = float(np.median(dt))
    is_uniform = bool(np.all(np.abs(dt - dt_med) <= uniform_rtol * dt_med))
    if is_uniform:
        h = float(np.mean(dt))
        if (n - 1) % 2 == 0:
            val = (h / 3.0) * float(ya[0] + ya[-1] + 4.0 * np.sum(ya[1:-1:2]) + 2.0 * np.sum(ya[2:-2:2]))
        elif n == 4:
            val = (3.0 * h / 8.0) * float(ya[0] + 3.0 * ya[1] + 3.0 * ya[2] + ya[3])
        else:
            # 1/3-Regel bis n-4, 3/8-Regel für die letzten drei Teilintervalle
            s13 = (h / 3.0) * float(ya[0] + ya[-4] + 4.0 * np.sum(ya[1:-4:2]) + 2.0 * np.sum(ya[2:-5:2]))
            s38 = (3.0 * h / 8.0) * float(ya[-4] + 3.0 * ya[-3] + 3.0 * ya[-2] + ya[-1])
            val = s13 + s38
        method = "simpson_uniform"
    else:
        # Nicht-äquidistante zusammengesetzte Simpson-Formel (2-Panel-Lagrange + Trapezrest)
        warnings.append("Nicht-äquidistantes Raster: nicht-uniformes Simpson verwendet.")
        val = 0.0
        i = 0
        while i + 2 < n:
            h0 = ta[i + 1] - ta[i]
            h1 = ta[i + 2] - ta[i + 1]
            hsum = h0 + h1
            val += (hsum / 6.0) * ((2.0 - h1 / h0) * ya[i] + (hsum * hsum / (h0 * h1)) * ya[i + 1] + (2.0 - h0 / h1) * ya[i + 2])
            i += 2
        if i == n - 2:
            val += 0.5 * (ta[-1] - ta[-2]) * (ya[-1] + ya[-2])
        method = "simpson_nonuniform"
    trap = integrate_trapezoid(ta, ya).value
    return IntegrationResult(float(val), abs(float(val) - trap), method, int(n), (float(ta[0]), float(ta[-1])), warnings)

def integrate_with_grid_refinement(t: FloatSeq, y: FloatSeq) -> IntegrationResult:
    '''Schätzt den Diskretisierungsfehler über Simpson-Vergleich bzw. grobe Richardson-Differenz.
    Args:
        t: Streng monoton steigende Stützstellen.
        y: Zugehörige Funktionswerte.
    Returns:
        IntegrationResult: Auditierter Simpson-Wert inkl. Fehlerabschätzung.
    '''
    s = integrate_simpson(t, y)
    tr = integrate_trapezoid(t, y)
    ta, ya = _check_xy(t, y)
    if ta.size >= 5:
        tr_coarse = integrate_trapezoid(ta[::2], ya[::2]).value
        err_est = abs(tr.value - tr_coarse) / 3.0
    else:
        err_est = abs(s.value - tr.value)
    return IntegrationResult(s.value, err_est, f"{s.method}_audited", s.n_points, s.domain, s.warnings)

def integrate_chebyshev_coeffs(a_cheb: FloatSeq, a: float = -1.0, b: float = 1.0) -> float:
    '''Berechnet das exakte Integral einer Tschebyscheff-Reihe sum a_k T_k(x) über [a, b] in [-1, 1].
    Args:
        a_cheb: Tschebyscheff-Koeffizienten.
        a: Untere Integrationsgrenze in [-1, 1].
        b: Obere Integrationsgrenze in [-1, 1].
    Returns:
        float: Exakter Integralwert über [a, b].
    '''
    c = np.asarray(a_cheb, dtype=float)
    if c.ndim != 1 or c.size == 0:
        raise ValueError("a_cheb muss ein nicht-leeres 1D-Array sein.")
    # Wiederverwendung der zentralen Matrix-/Gewichtshelfer (inkl. Cython-Pfad)
    if a == -1.0 and b == 1.0:
        return float(np.dot(c, cheb_gewichtsvektor_T(c.size, ausgabe=False)))
    anti = cheb_integrations_matrix(c.size, quadratisch=False, ausgabe=False) @ c
    return float(clenshaw_eval(anti, float(b)) - clenshaw_eval(anti, float(a)))

def integrate_clenshaw_curtis(f: Callable[[float], float], a: float, b: float, n: int = 64) -> IntegrationResult:
    '''Clenshaw-Curtis-Quadratur auf Tschebyscheff-Lobatto-Knoten (gerades n empfohlen).
    Args:
        f: Zu integrierende Funktion.
        a: Untere Integrationsgrenze.
        b: Obere Integrationsgrenze.
        n: Anzahl der Teilintervalle (>= 2).
    Returns:
        IntegrationResult: Integralwert und Fehlerschätzung aus den letzten Koeffizienten.
    '''
    if n < 2:
        raise ValueError("n muss >= 2 sein.")
    theta = np.pi * np.arange(n + 1, dtype=float) / n
    x_std = np.cos(theta)
    x = 0.5 * (b - a) * x_std + 0.5 * (a + b)
    fx = np.array([float(f(float(xi))) for xi in x], dtype=float)
    # Koeffizienten über DCT-I mittels reeller FFT in O(n log n)
    v = np.concatenate([fx, fx[-2:0:-1]])
    ak = np.asarray(np.real(np.fft.rfft(v)) / n, dtype=float)
    ak[0] *= 0.5
    ak[-1] *= 0.5
    val = 0.5 * (b - a) * integrate_chebyshev_coeffs(ak, -1.0, 1.0)
    err = 0.5 * abs(b - a) * float(np.sum(np.abs(ak[-2:])))
    return IntegrationResult(float(val), err, "clenshaw_curtis", int(n + 1), (float(a), float(b)))

def integrate_gauss_legendre(f: Callable[[float], float], a: float, b: float, n: int = 32) -> IntegrationResult:
    '''Gauss-Legendre-Quadratur über den Golub-Welsch-Algorithmus (rein NumPy).
    Args:
        f: Zu integrierende Funktion.
        a: Untere Integrationsgrenze.
        b: Obere Integrationsgrenze.
        n: Anzahl der Quadraturknoten (>= 1).
    Returns:
        IntegrationResult: Integralwert und Metadaten.
    '''
    if n < 1:
        raise ValueError("n muss >= 1 sein.")
    if n == 1:
        nodes = np.array([0.0])
        weights = np.array([2.0])
    else:
        # Symmetrische tridiagonale Jacobi-Matrix für Legendre-Polynome
        idx = np.arange(1, n, dtype=float)
        beta = idx / np.sqrt(4.0 * idx * idx - 1.0)
        j_mat = np.diag(beta, 1) + np.diag(beta, -1)
        nodes, eigvecs = np.linalg.eigh(j_mat)
        weights = 2.0 * (eigvecs[0, :] ** 2)
    x = 0.5 * (b - a) * nodes + 0.5 * (a + b)
    fx = np.array([float(f(float(xi))) for xi in x], dtype=float)
    val = 0.5 * (b - a) * float(np.dot(weights, fx))
    return IntegrationResult(val, float("nan"), "gauss_legendre", int(n), (float(a), float(b)))

def integrate_romberg(f: Callable[[float], float], a: float, b: float, tol: float = 1e-12, max_level: int = 12) -> IntegrationResult:
    '''Romberg-Integration (Richardson-Extrapolation) mit Konvergenzschranke.
    Args:
        f: Zu integrierende Funktion.
        a: Untere Integrationsgrenze.
        b: Obere Integrationsgrenze.
        tol: Relative Konvergenztoleranz.
        max_level: Maximale Extrapolationsstufe.
    Returns:
        IntegrationResult: Extrapolierter Integralwert und geschätzter Fehler.
    '''
    r = np.zeros((max_level + 1, max_level + 1), dtype=float)
    h = float(b - a)
    r[0, 0] = 0.5 * h * (float(f(a)) + float(f(b)))
    n_pts = 2
    err = math.inf
    level = 0
    for i in range(1, max_level + 1):
        h *= 0.5
        n_sub = 1 << (i - 1)
        s = sum(float(f(a + (2 * k - 1) * h)) for k in range(1, n_sub + 1))
        n_pts += n_sub
        r[i, 0] = 0.5 * r[i - 1, 0] + h * s
        for j in range(1, i + 1):
            factor = float(4**j)
            r[i, j] = r[i, j - 1] + (r[i, j - 1] - r[i - 1, j - 1]) / (factor - 1.0)
        err = abs(r[i, i] - r[i - 1, i - 1])
        level = i
        if err <= tol * max(1.0, abs(r[i, i])):
            return IntegrationResult(float(r[i, i]), err, "romberg", n_pts, (float(a), float(b)))
    return IntegrationResult(float(r[level, level]), err, "romberg", n_pts, (float(a), float(b)), ["max_level erreicht."])

def integrate_adaptive_simpson(f: Callable[[float], float], a: float, b: float, tol: float = 1e-10, max_depth: int = 20) -> IntegrationResult:
    '''Rekursive adaptive Simpson-Integration für steile Transienten und Pulse.
    Args:
        f: Zu integrierende Funktion.
        a: Untere Integrationsgrenze.
        b: Obere Integrationsgrenze.
        tol: Globale Fehlerschranke.
        max_depth: Maximale Rekursionstiefe.
    Returns:
        IntegrationResult: Adaptiver Integralwert inkl. Fehlerschätzung.
    '''
    eval_count = [3]
    def _simpson(x0: float, x2: float, f0: float, fm: float, f2: float) -> float:
        return (x2 - x0) * (f0 + 4.0 * fm + f2) / 6.0
    def _recurse(x0: float, x2: float, f0: float, fm: float, f2: float, whole: float, eps: float, depth: int) -> Tuple[float, float]:
        xm = 0.5 * (x0 + x2)
        xl = 0.5 * (x0 + xm)
        xr = 0.5 * (xm + x2)
        fl = float(f(xl))
        fr = float(f(xr))
        eval_count[0] += 2
        left = _simpson(x0, xm, f0, fl, fm)
        right = _simpson(xm, x2, fm, fr, f2)
        delta = left + right - whole
        # Richardson-Korrektur (1/15) bei erfüllter Fehlertoleranz
        if depth <= 0 or abs(delta) <= 15.0 * eps:
            return left + right + delta / 15.0, abs(delta) / 15.0
        vl, el = _recurse(x0, xm, f0, fl, fm, left, 0.5 * eps, depth - 1)
        vr, er = _recurse(xm, x2, fm, fr, f2, right, 0.5 * eps, depth - 1)
        return vl + vr, el + er
    fa = float(f(a))
    fb = float(f(b))
    fm = float(f(0.5 * (a + b)))
    whole = _simpson(a, b, fa, fm, fb)
    val, err = _recurse(float(a), float(b), fa, fm, fb, whole, tol, max_depth)
    return IntegrationResult(float(val), float(err), "adaptive_simpson", eval_count[0], (float(a), float(b)))


# vereinfachte NTT mit galois Felder / primitive Einheitswurzel und der inversen NTT

def is_prime(x):
    '''Prüft, ob x eine Primzahl ist.
    Args:
        x (int): Zahl, die auf Primzahl geprüft werden soll.

    Returns:
        bool: True, wenn x eine Primzahl ist, sonst False.
    '''
    return x > 1 and all(x % i != 0 for i in range(2, int(x**0.5) + 1))

def find_primitive_root(p):
    '''Findet die kleinste primitive Einheitswurzel der Ordnung p - 1 modulo p.
    Args:
        p (int): Primzahl, für die die primitive Einheitswurzel gefunden werden soll.
    Returns:
        int: Kleinste primitive Einheitswurzel der Ordnung p - 1 modulo p.
    '''
    phi = p - 1
    factors = set()
    d = 2 # Startwert für die Primfaktorprüfung
    temp = phi
    while d * d <= temp: # Prüfe alle möglichen Primfaktoren bis zur Quadratwurzel von temp
        while temp % d == 0:
            factors.add(d) # Primfaktor d hinzufügen
            temp //= d # Teile temp durch den gefundenen Primfaktor d
        d += 1 # Nächster möglicher Primfaktor
    if temp > 1:
        factors.add(temp) # Falls temp selbst eine Primzahl ist, füge sie hinzu
    
    # Kleinstes g finden, für das g^((p-1)/q) != 1 mod p für alle Primfaktoren q
    for g in range(2, p):
        if all(pow(g, phi // q, p) != 1 for q in factors):
            return g
    return None

def find_nth_root_of_unity(p, N):
    if (p - 1) % N != 0:
        raise ValueError(f"N={N} muss p-1={p-1} teilen!")
    g = find_primitive_root(p)
    return pow(g, (p - 1) // N, p)

def horner(coeffs, x, p):
    '''Berechnet den Wert eines Polynoms an einem Punkt x modulo p mittels Horner-Schema.

    Args:
        coeffs (array-like): Koeffizienten des Polynoms.
        x (int): Auswertungspunkt.
        p (int): Primzahl für das endliche Feld F_p.

    Returns:
        int: Wert des Polynoms an x modulo p.
    '''
    result = 0
    for coeff in reversed(coeffs):
        result = (result * x + int(coeff)) % p
    return result

def ntt_via_horner(coeffs, w, p, N):
    '''Berechnet die Vorwärts-NTT eines Polynoms über das Horner-Schema.

    Args:
        coeffs (array-like): Koeffizienten des Polynoms.
        w (int): Primitive Einheitswurzel der Ordnung N modulo p.
        p (int): Primzahl für das endliche Feld F_p.
        N (int): Anzahl der Auswertungspunkte (Ordnung der Einheitswurzel).

    Returns:
        tuple: Punkte (x-Werte) und Werte (f(x) modulo p) als NumPy-Arrays.
    '''
    points = [pow(w, k, p) for k in range(N)]
    values = [horner(coeffs, x, p) for x in points]
    return np.array(points), np.array(values)

# Inverse NTT (rekonstruiert die Koeffizienten!)
def inverse_ntt(values, w, p):
    '''Berechnet die inverse NTT und rekonstruiert die Koeffizienten des Polynoms.

    Args:
        values (array-like): Werte des Polynoms an den NTT-Punkten.
        w (int): Primitive Einheitswurzel der Ordnung N modulo p.
        p (int): Primzahl für das endliche Feld F_p.

    Returns:
        np.ndarray: Rekonstruierte Koeffizienten des Polynoms modulo p.
    '''
    N = len(values)
    N_inv = pow(N, -1, p)  # Modulares Inverses von N
    w_inv = pow(w, -1, p)  # Modulares Inverses von w
    
    coeffs = np.zeros(N, dtype=int)
    for i in range(N):
        s = sum(int(values[j]) * pow(w_inv, i * j, p) for j in range(N))
        coeffs[i] = (s * N_inv) % p
    return coeffs

def next_prime_from_coeffs(coeffs):
    '''Findet die kleinste Primzahl, die größer als der größte Koeffizient des Polynoms ist.

    Args:
        coeffs (array-like): Koeffizienten des Polynoms.

    Returns:
        int: Nächste Primzahl größer als max(abs(coeffs)).
    '''
    candidate = int(max(abs(coeffs))) + 1
    while not is_prime(candidate):
        candidate += 1
    return candidate

def next_ntt_prime(coeffs, N):
    '''Findet die kleinste Primzahl der Form k * N + 1, die größer als der größte Koeffizient des Polynoms ist.

    Args:
        coeffs (array-like): Koeffizienten des Polynoms.
        N (int): Ordnung der Einheitswurzel für die NTT.

    Returns:
        int: Nächste Primzahl der Form k * N + 1 größer als max(abs(coeffs)).
    '''
    max_coeff = int(max(abs(x) for x in coeffs))

    # Kleinstes k finden, sodass k * N + 1 > max_coeff
    k = max(1, (max_coeff // N) + 1)
    while True:
        candidate = k * N + 1
        if is_prime(candidate):
            return candidate
        k += 1

def find_next_N(length):
    '''Findet die nächste geeignete Ordnung N für die NTT, basierend auf der Länge der Koeffizienten.

    Args:
        length (int): Länge der Koeffizienten des Polynoms.

    Returns:
        int: Nächste Zweierpotenz N >= length.
    '''
    if length <= 1:
        return 1
    return 1 << (length - 1).bit_length()
    
def find_roots_from_ntt(coeffs, points, values, p):
    '''Extrahiert alle Nullstellen in F_p aus einer berechneten NTT (inkl. Prüfung für x = 0).

    Args:
        coeffs (array-like): Koeffizienten des Polynoms.
        points (array-like): Auswertungspunkte (Potenzen der Einheitswurzel w).
        values (array-like): NTT-Werte f(points) modulo p.
        p (int): Primzahl für das endliche Feld F_p.

    Returns:
        list[int]: Liste aller gefundenen Nullstellen in F_p.
    '''
    roots = [int(points[i]) for i in range(len(values)) if values[i] == 0]
    if horner(coeffs, 0, p) == 0:
        roots.append(0)
    return roots

# alternativ für Komplexe Nullstellen 
def durand_kerner(coeffs, tol=1e-12, max_iter=1000):
    # coeffs aufsteigend: [c0, c1, ..., cn], normieren auf führenden Koeff. = 1
    c = np.array(coeffs, dtype=complex)
    c = c / c[-1]
    deg = len(c) - 1

    # Startwerte auf einem Kreis in der komplexen Ebene (keine reine Symmetrie!)
    roots = np.array([complex(0.4, 0.9)**k for k in range(deg)])

    def eval_poly(z):
        res = 0
        for coeff in reversed(c):
            res = res * z + coeff
        return res

    for _ in range(max_iter):
        next_roots = np.copy(roots)
        for i in range(deg):
            denom = 1
            for j in range(deg):
                if i != j:
                    denom *= (roots[i] - roots[j])
            next_roots[i] = roots[i] - eval_poly(roots[i]) / denom
        if np.max(np.abs(next_roots - roots)) < tol:
            return next_roots
        roots = next_roots
    return roots

def find_roots_fp2(coeffs, p, r):
    """Findet alle Nullstellen a + b*i in F_{p^2} mit i^2 = r mod p."""
    roots = []
    for a in range(p):
        for b in range(p):
            # Horner-Schema in F_{p^2}: (real, imag) * (a, b) + c
            re, im = 0, 0
            for coeff in reversed(coeffs):
                new_re = (re * a + im * b * r + int(coeff)) % p
                new_im = (re * b + im * a) % p
                re, im = new_re, new_im
            if re == 0 and im == 0:
                roots.append((a, b))
    return roots

def find_non_residue(p):
    # Testet zuerst r = p - 1 (entspricht -1), sonst 2, 3, ...
    for r in [p - 1] + list(range(2, p - 1)):
        if pow(r, (p - 1) // 2, p) == p - 1:
            return r

def fp2_mul(u, v, p, r):
    """Multipliziert zwei Zahlen (a, b) und (c, d) in F_{p^2} mit i^2 = r mod p."""
    a, b = u
    c, d = v
    return ((a * c + b * d * r) % p, (a * d + b * c) % p)

def roots_to_poly_fp2(roots, lead_coeff, p, r):
    """Inverse von find_roots_fp2: baut das Polynom aus den Nullstellen wieder zusammen."""
    # Startpolynom: P(x) = 1 -> [(1, 0)]
    poly = [(1, 0)]
    for root in roots:
        neg_root = (-root[0] % p, -root[1] % p)
        # Neues Polynom = poly * (x - root)
        new_poly = [(0, 0)] * (len(poly) + 1)
        for i, coeff in enumerate(poly):
            # Term * (-root)
            prod = fp2_mul(coeff, neg_root, p, r)
            new_poly[i] = ((new_poly[i][0] + prod[0]) % p, (new_poly[i][1] + prod[1]) % p)
            # Term * x (eine Potenz nach rechts schieben)
            new_poly[i + 1] = ((new_poly[i + 1][0] + coeff[0]) % p, (new_poly[i + 1][1] + coeff[1]) % p)
        poly = new_poly

    # Mit dem führenden Koeffizienten skalieren (Realteil reicht, da Imaginärteil 0 wird)
    return [((coeff[0] * lead_coeff) % p) for coeff in poly]

def format_fp2_root(root, p):
    '''Formatiert eine Nullstelle (a, b) in F_{p^2} als lesbare Zeichenkette.
    Args:
        root (tuple): Nullstelle (a, b) in F_{p^2}.
        p (int): Primzahl des Grundfeldes F_p.
    Returns:
        str: Lesbare Darstellung der Nullstelle.
    '''
    a, b = root
    # Werte > p // 2 als negative Zahl darstellen (z. B. 6 mod 7 -> -1)
    a_sym = a if a <= p // 2 else a - p
    b_sym = b if b <= p // 2 else b - p

    if b_sym == 0:
        return f"{a_sym}"
    sign = "+" if b_sym > 0 else "-"
    b_abs = abs(b_sym)
    b_str = "i" if b_abs == 1 else f"{b_abs}i"

    if a_sym == 0:
        return f"{b_str}" if b_sym > 0 else f"-{b_str}"
    return f"{a_sym} {sign} {b_str}"

