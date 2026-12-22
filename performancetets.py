#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Performance- und Korrektheits-Benchmark fuer cheb (Cython + OpenMP) vs. reines Python vs. natives int.
"""

from __future__ import annotations

import math
import statistics
import sys
import time

import cheb
import cheblib as ch

# Schutz vor Pythons 4300-Ziffern-Limit fuer str()/repr()
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

def _ntt_len_for_digits(stellen: int) -> int:
    """Berechnet die naechste Zweierpotenz fuer Basis 1000 ohne str()."""
    na = (stellen + 3) // 3
    target = 2 * na - 1
    n = 1
    while n < target:
        n <<= 1
    return n

def _bench_fn(fn, repeats: int) -> float:
    """Gibt die Median-Laufzeit in Millisekunden zurueck."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def bench_ntt_crt_mult() -> None:
    print("=" * 90)
    print("1. ntt_crt_mult_festkomma: Cython+OpenMP vs. reines Python (_HAS_CYTHON=False) vs. int")
    print("   OpenMP (3 Threads) ist in cheb.pyx ab n >= 2048 (~3100 Stellen) aktiv")
    print("=" * 90)
    print(
        f"{'Stellen':>8s} {'n (NTT)':>8s} {'Cython ms':>11s} {'PurePy ms':>11s} "
        f"{'Speedup':>9s} {'int ms':>9s} {'Check':>8s}"
    )
    print("-" * 90)

    test_cases = [
        (500, 10),
        (1500, 5),
        (3200, 5),   # Knapp ueber n >= 2048 (OpenMP aktiv)
        (6000, 5),
        (12000, 3),
        (24000, 3),
        (48000, 2),
    ]

    orig_cy = ch._HAS_CYTHON
    orig_ext = ch._HAS_CY_EXT

    try:
        for stellen, repeats in test_cases:
            x = math.isqrt(2 * 10 ** (2 * stellen))
            y = math.isqrt(3 * 10 ** (2 * stellen))
            n_ntt = _ntt_len_for_digits(stellen)
            eins = 10**stellen

            # 1) Natives Python-int als Referenz
            ref = (x * y) // eins
            t_int = _bench_fn(lambda: (x * y) // eins, repeats)

            # 2) Cython + OpenMP
            r_cy = cheb.ntt_crt_mult_festkomma_cy(x, y, stellen)
            assert r_cy == ref, f"Cython-Abweichung bei stellen={stellen}: diff={r_cy - ref}"
            med_cy = _bench_fn(lambda: cheb.ntt_crt_mult_festkomma_cy(x, y, stellen), repeats)

            # 3) Echtes reines Python (Cython-Flags temporaer deaktiviert)
            if stellen <= 12000:
                ch._HAS_CYTHON = False
                ch._HAS_CY_EXT = False
                r_py = ch.ntt_crt_mult_festkomma(x, y, stellen, ausgabe=False)
                assert r_py == ref, f"PurePy-Abweichung bei stellen={stellen}: diff={r_py - ref}"
                py_repeats = repeats if stellen <= 6000 else 1
                med_py = _bench_fn(
                    lambda: ch.ntt_crt_mult_festkomma(x, y, stellen, ausgabe=False),
                    py_repeats,
                )
                ch._HAS_CYTHON = orig_cy
                ch._HAS_CY_EXT = orig_ext
                py_str = f"{med_py:11.2f}"
                spd_str = f"{med_py / med_cy:8.1f}x"
            else:
                py_str = f"{'skip':>11s}"
                spd_str = f"{'-':>9s}"

            print(
                f"{stellen:8d} {n_ntt:8d} {med_cy:11.2f} {py_str} "
                f"{spd_str} {t_int:9.3f} {'OK':>8s}"
            )
    finally:
        ch._HAS_CYTHON = orig_cy
        ch._HAS_CY_EXT = orig_ext


def bench_algorithmen() -> None:
    print("\n" + "=" * 90)
    print("2. High-Level-Algorithmen (Cython-Backend aktiv)")
    print("=" * 90)

    for stellen in (1000, 6000, 12000, 24000):
        t0 = time.perf_counter()
        pi_str, terms = ch.pi_chudnovsky_ntt(stellen=stellen, ausgabe=False)
        dt = (time.perf_counter() - t0) * 1000.0
        print(f"  pi_chudnovsky_ntt({stellen:5d} Stellen, {terms:4d} Terme): {dt:9.2f} ms  ({pi_str[:18]}...)")

    print()
    for stellen in (120, 500, 1500, 3000):
        t0 = time.perf_counter()
        root_str = ch.newton_raphson_tschebyschow_ntt(
            c=[1, -2], e=[2, 0], x0="1.5", stellen=stellen, ausgabe=False
        )
        dt = (time.perf_counter() - t0) * 1000.0
        print(
            f"  newton_raphson_tschebyschow_ntt(sqrt(2), {stellen:4d} Stellen): "
            f"{dt:9.2f} ms  ({root_str[:18]}...)"
        )


def main() -> None:
    print(f"Cython aktiv: _HAS_CYTHON={ch._HAS_CYTHON}, _HAS_CY_EXT={ch._HAS_CY_EXT}")
    print(f"cheb geladen aus: {cheb.__file__}\n")
    bench_ntt_crt_mult()
    bench_algorithmen()


if __name__ == "__main__":
    main()
