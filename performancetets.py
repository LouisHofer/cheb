#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bench_cheb.py
Performance- und Korrektheits-Benchmark fuer cheb (Cython + OpenMP) vs. Python-Fallback.
"""

from __future__ import annotations

import math
import statistics
import time

import cheb
import cheblib as ch


def _python_ntt_crt_mult(x_int: int, y_int: int, stellen: int) -> int:
    """Reine Python-Referenz ohne Cython-Dispatch."""
    if x_int == 0 or y_int == 0:
        return 0

    def zu_vektor(val: int) -> list[int]:
        v: list[int] = []
        while val > 0:
            v.append(val % 1000)
            val //= 1000
        return v

    a = zu_vektor(abs(x_int))
    b = zu_vektor(abs(y_int))

    # Erzwingt reinen Python-Pfad in poly_mult_mod (list statt uint64-ndarray)
    felder = [ch.poly_mult_mod(a, b, p, g, ausgabe=False) for p, g in ch.PRIMES]
    laenge = len(felder[0])
    gefaltet = [ch.crt([int(feld[i]) for feld in felder], ausgabe=False) for i in range(laenge)]

    ergebnis = 0
    basis_potenz = 1
    uebertrag = 0
    for wert in gefaltet:
        gesamt = wert + uebertrag
        ergebnis += (gesamt % 1000) * basis_potenz
        uebertrag = gesamt // 1000
        basis_potenz *= 1000
    ergebnis += uebertrag * basis_potenz

    vz = -1 if (x_int < 0) ^ (y_int < 0) else 1
    return vz * (ergebnis // (10**stellen))


def bench_ntt_crt_mult() -> None:
    print("=" * 84)
    print("1. Benchmark: ntt_crt_mult_festkomma (Cython+OpenMP vs. Python vs. int)")
    print("   Hinweis: OpenMP (3 Threads) greift in cheb.pyx ab n >= 2048 (~3100 Stellen)")
    print("=" * 84)
    print(f"{'Stellen':>8s} {'n (NTT)':>8s} {'Cython ms':>11s} {'Python ms':>11s} {'Speedup':>9s} {'int ms':>9s} {'Check':>8s}")
    print("-" * 84)

    test_cases = [
        (500, 10),
        (1500, 5),
        (3200, 5),   # Knapp ueber n >= 2048 (OpenMP aktiv)
        (6000, 5),
        (12000, 3),
        (24000, 3),
    ]

    for stellen, repeats in test_cases:
        x = math.isqrt(2 * 10 ** (2 * stellen))
        y = math.isqrt(3 * 10 ** (2 * stellen))

        na = (len(str(x)) + 2) // 3
        nb = (len(str(y)) + 2) // 3
        target = na + nb - 1
        n_ntt = 1
        while n_ntt < target:
            n_ntt <<= 1

        # Exakte Referenz mit Python-int
        t0 = time.perf_counter()
        ref = (x * y) // (10**stellen)
        t_int = (time.perf_counter() - t0) * 1000.0

        # Cython-Warmup
        r_cy = cheb.ntt_crt_mult_festkomma_cy(x, y, stellen)
        assert r_cy == ref, f"Fehler bei stellen={stellen}: diff={r_cy - ref}"

        cy_times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            cheb.ntt_crt_mult_festkomma_cy(x, y, stellen)
            cy_times.append((time.perf_counter() - t0) * 1000.0)
        med_cy = statistics.median(cy_times)

        # Python-Fallback nur bis 6000 Stellen voll messen, darueber 1 Lauf
        py_repeats = repeats if stellen <= 6000 else 1
        py_times = []
        for _ in range(py_repeats):
            t0 = time.perf_counter()
            r_py = _python_ntt_crt_mult(x, y, stellen)
            py_times.append((time.perf_counter() - t0) * 1000.0)
            assert r_py == ref, f"Python-Fehler bei stellen={stellen}"
        med_py = statistics.median(py_times)

        speedup = med_py / med_cy if med_cy > 0 else float("inf")
        print(f"{stellen:8d} {n_ntt:8d} {med_cy:11.2f} {med_py:11.2f} {speedup:8.1f}x {t_int:9.3f} {'OK':>8s}")


def bench_algorithmen() -> None:
    print("\n" + "=" * 84)
    print("2. Benchmark: High-Level-Algorithmen (Cython-Backend aktiv)")
    print("=" * 84)

    for stellen in (1000, 6000, 12000):
        t0 = time.perf_counter()
        pi_str, terms = ch.pi_chudnovsky_ntt(stellen=stellen, ausgabe=False)
        dt = (time.perf_counter() - t0) * 1000.0
        print(f"  pi_chudnovsky_ntt({stellen:5d} Stellen, {terms:4d} Terme): {dt:8.2f} ms  (Start: {pi_str[:18]}...)")

    # Newton-Raphson-Tschebyscheff: x^2 - 2 = 0 -> sqrt(2)
    for stellen in (120, 500, 1500):
        t0 = time.perf_counter()
        root_str = ch.newton_raphson_tschebyschow_ntt(
            c=[1, -2], e=[2, 0], x0="1.5", stellen=stellen, ausgabe=False
        )
        dt = (time.perf_counter() - t0) * 1000.0
        print(f"  newton_raphson_tschebyschow_ntt(sqrt(2), {stellen:4d} Stellen): {dt:8.2f} ms  (Start: {root_str[:18]}...)")


def main() -> None:
    print(f"Cython aktiv: _HAS_CYTHON={ch._HAS_CYTHON}, _HAS_CY_EXT={ch._HAS_CY_EXT}")
    print(f"cheb geladen aus: {cheb.__file__}\n")
    bench_ntt_crt_mult()
    bench_algorithmen()


if __name__ == "__main__":
    main()
