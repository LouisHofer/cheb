"""
Beispielskript für die Verwendung von cheblib.py
"""

from __future__ import annotations
import time
from fractions import Fraction
import numpy as np
import cheblib as ch

# Globale Ausgabe aktivieren: zeigt Koeffizienten, Matrizen & Rechenschritte
# Stellenanzahl für Berechnungen setzen
ch.AUSGABE = True
ch.stellen = 8

# 1. Polynomnullstellen & Power-Matrix
p1 = np.polynomial.polynomial.polymul([1.0, 0.0, 1.0], [0.25, -1.0, 1.0])
p_monom = np.polynomial.polynomial.polymul(p1, [0.8, 1.0])
a_cheb = ch.potenz_zu_cheb(p_monom)
erg = ch.nullstellen_colleague(a_cheb, methode="balanced", verfeiner_methode="newton")
print("Gefundene reelle Nullstellen:", erg.wurzeln_reell)

# Pi-Berechnung
pi_chud, terme = ch.pi_chudnovsky_ntt()
print(f"Pi (Chudnovsky, {terme} Terme): {pi_chud}")

# Newton-Raphson-Tschebyscheff-Verfahren mit NTT für x^3 + 7x - 9 = 0
x_root = ch.newton_raphson_tschebyschow_ntt([1, 7, -9], [3, 1, 0])
print("Nullstelle x^3 + 7x - 9 = 0:", x_root)




"""Divisionstest für ein kubisches Polynom."""
print("1. Polynom & Deflation (x^3 - 2x - 5) ===")
c = [1.0, 0.0, -2.0, -5.0]
e = [3, 2, 1, 0]

t0 = time.perf_counter()
r_str = ch.newton_raphson_tschebyschow_ntt(
    c=c, e=e, x0="2.5", stellen=120, puffer=30, ausgabe=False
)
dt = (time.perf_counter() - t0) * 1000.0
r = float(r_str)
q, rem = ch.deflate_monic_desc(c, r)
disc = q[1] ** 2 - 4.0 * q[0] * q[2]
print(f"  r (120 Stellen): {r_str[:40]}... ({dt:.2f} ms)")
print(f"  q = {[round(v, 8) for v in q]}, rest = {rem:.3e}, disc = {disc:.6f}")
assert abs(rem) < 1e-11
assert disc < 0.0

print("\n=== 2. x^2 + 1 (keine reellen Nullstellen) ===")
disc_x2p1 = 0.0**2 - 4.0 * 1.0 * 1.0
assert disc_x2p1 < 0.0
a_x2p1 = ch.potenz_zu_cheb([1.0, 0.0, 1.0], ausgabe=False)
roots_col = ch.nullstellen_colleague(a_x2p1, nur_im_intervall=True, ausgabe=False)
assert len(roots_col.wurzeln_reell) == 0
print("  Bestaetigt: keine reellen Nullstellen im Intervall.")


def test_10k_reference() -> None:
    """10'000-Stellen-Referenzvergleich für x*ln(x)-1 & x^3-2x-5."""
    print("\n10'000-Stellen-Test (x*ln(x)-1 & x^3-2x-5) ===")
    try:
        import mpmath as mp
    except ImportError:
        print("  Hinweis: mpmath nicht installiert -> 10k-Referenzvergleich uebersprungen.")
        return

    stellen = 10_000
    mp.mp.dps = stellen + 60
    eps = mp.mpf(10) ** (-(stellen + 10))

    def nr_cheb_mp(f, df, d2f, x0: str, max_iter: int = 100):
        x = mp.mpf(x0)
        for it in range(1, max_iter + 1):
            fx = f(x)
            fpx = df(x)
            if fpx == 0:
                break
            u = fx / fpx
            korr = d2f(x) * u * u / (2 * fpx)
            if abs(u) > 0 and 2 * abs(korr) < abs(u):
                x_neu = x - u - korr
            else:
                x_neu = x - u
            if abs(x_neu - x) < eps:
                return x_neu, it
            x = x_neu
        return x, max_iter

    t0 = time.perf_counter()
    r_ln, it_ln = nr_cheb_mp(
        lambda x: x * mp.log(x) - 1,
        lambda x: mp.log(x) + 1,
        lambda x: 1 / x,
        "2.0",
    )
    print(f"  x*ln(x)-1: {it_ln} Iter., {time.perf_counter() - t0:.2f} s, {mp.nstr(r_ln, 24)}...")
    assert abs(r_ln * mp.log(r_ln) - 1) < eps

    t0 = time.perf_counter()
    r_c, it_c = nr_cheb_mp(
        lambda x: x**3 - 2 * x - 5,
        lambda x: 3 * x**2 - 2,
        lambda x: 6 * x,
        "2.5",
    )
    print(f"  x^3-2x-5:  {it_c} Iter., {time.perf_counter() - t0:.2f} s, {mp.nstr(r_c, 24)}...")
    assert abs(r_c**3 - 2 * r_c - 5) < eps

    # Auch cheblib-NTT gegen 10k-Referenz bei x^3-2x-5 (falls Laufzeit akzeptabel)
    t0 = time.perf_counter()
    r_ntt = ch.newton_raphson_tschebyschow_ntt(
        c=[1, -2, -5], e=[3, 1, 0], x0="2.5", stellen=stellen, puffer=30, max_iter=15, ausgabe=False
    )
    dt_ntt = time.perf_counter() - t0
    ref_prefix = mp.nstr(r_c, 50)
    print(f"  cheblib NTT (10k, {dt_ntt:.2f} s): {r_ntt[:52]} (ref: {ref_prefix})")


test_10k_reference()

# Variante A: Funktion f auf [a, b]
f = lambda x: x**3 - x
bil = ch.cheb_flächenbilanz_funktion(f, a=-1.5, b=1.5, N=16, ausgabe=False)

print(f"Intervall:        {bil.intervall}")
print(f"Innen-Nullstellen: {bil.nullstellen}")
for xl, xr, fl, typ in bil.teilintervalle:
    print(f"  [{xl:+.4f}, {xr:+.4f}] ({typ}): {fl:+.8f}")
print(f"Positiv / Negativ: {bil.positive_fläche:.8f} / {bil.negative_fläche:.8f}")
print(f"Netto / Gesamt:    {bil.netto_fläche:.8f} / {bil.gesamt_fläche:.8f}")
print(f"Direkt / Fehler:   {bil.direktes_integral:.8f} / {bil.bilanz_fehler:.3e}")

# Variante B: Monom-Polynom zuerst in Tschebyscheff-Basis wandeln
p_monom = np.array([0.0, -1.0, 0.0, 1.0])  # -x + x^3
a_cheb = ch.potenz_zu_cheb(p_monom, ausgabe=False)
bil_cheb = ch.cheb_flächenbilanz(a_cheb, a=-1.0, b=1.0, ausgabe=False)

N = 5
# 1) Gewichtsvektor T_k auf [-1, 1] (exakt als Fraction vs. cheblib)
w_exact = np.array(
    [Fraction(2, 1 - k * k) if k % 2 == 0 else Fraction(0) for k in range(N)],
    dtype=object,
)
w_lib = ch.cheb_gewichtsvektor_T(N, ausgabe=False)
max_err_w = float(np.max(np.abs(w_lib - w_exact.astype(float))))
print("Gewichtsvektor max_err:", max_err_w)

# 2) Vandermonde-Matrix V[k, j] = T_j(cos(theta_k)) an Chebyshev-Knoten
k_idx = np.arange(N)
theta = np.pi * (2 * k_idx + 1) / (2 * N)
t_nodes = np.cos(theta)
j_idx = np.arange(N)[:, None]
V_cos = np.cos(j_idx * theta[None, :]).T  # Form (N, N), Zeile k = Knoten k
V_rec = np.polynomial.chebyshev.chebvander(t_nodes, N - 1)
print("Vandermonde max_err (cos vs chebvander):", float(np.max(np.abs(V_cos - V_rec))))

# 3) Power-Matrizen (exakte Brueche gegen cheblib)
P_exact = ch.cheb_zu_potenz_matrix(N, exakt_int=True, ausgabe=False)
P_float = ch.cheb_zu_potenz_matrix(N, exakt_int=False, ausgabe=False)
Q_exact = ch.potenz_zu_cheb_matrix(N, exakte_brueche=True, ausgabe=False)
Q_float = ch.potenz_zu_cheb_matrix(N, exakte_brueche=False, ausgabe=False)

# Invertierbarkeitscheck: P * Q == I (und Q * P == I)
eye_err = float(np.max(np.abs(P_float @ Q_float - np.eye(N))))
print("P @ Q - I max_err:", eye_err)

# Eigene Hand-Eintraege gegen P_exact / Q_exact pruefen:
# hand_P = np.array([...], dtype=object)
# assert np.array_equal(hand_P, P_exact)
