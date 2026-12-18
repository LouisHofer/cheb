'''
Beispielcode für die Verwendung der Chebyshev-Bibliothek.
# getestet mit shift enter im interaktiv python 
'''
import numpy as np
import cheblib as ch

print([name for name in dir(ch) if "flaechen" in name or "flächen" in name])

# Polynomnullstellen
# p(x) = (x^2 + 1) * (x - 0.5)^2 * (x + 0.8), aufsteigende Potenzen
p1 = np.polynomial.polynomial.polymul([1.0, 0.0, 1.0], [0.25, -1.0, 1.0])
p_monom = np.polynomial.polynomial.polymul(p1, [0.8, 1.0])

c_poly = ch.potenz_zu_cheb(p_monom)
erg = ch.nullstellen_colleague(
    c_poly, a=-1.0, b=1.0, verfeiner_methode="mod_newton", merge_tol=1e-7
)
print("reell:", erg.wurzeln_reell, "komplex:", erg.wurzeln_komplex)


#  Transzendente Gleichung
f_dottie = lambda x: np.cos(x) - x
c_dot = ch.cheb_analyse(f_dottie, 0.0, 1.0, 20)
erg_dot = ch.nullstellen_colleague(c_dot, a=0.0, b=1.0)
print("cos(x)=x:", erg_dot.wurzeln_reell[0])


#  Schnittpunkte und Flächenbilanz
# f(x) = x^2 - 1, g(x) = sin(2x)
h = lambda x: (x**2 - 1.0) - np.sin(2.0 * x)
bil = ch.cheb_flächenbilanz_funktion(h, -2.0, 2.0, N=32)
print("Schnittpunkte:", bil.nullstellen, "netto:", bil.netto_fläche, "gesamt:", bil.gesamt_fläche)


#  Gedämpfte Schwingung
f_damp = lambda x: np.exp(-0.2 * x) * np.sin(5.0 * x)
w_damp = ch.nullstellen_subdivision(f_damp, 0.0, 6.0, grad=24)
print("Nullstellen:", w_damp)


#  Bestimmte Integrale
# Gauss-Integral auf [-2, 2] und Teilintervall [0, 1]
c_gauss = ch.cheb_analyse(lambda x: np.exp(-x**2), -2.0, 2.0, 32)
print("Gauss [-2, 2]:", ch.cheb_integral_bestimmt(c_gauss, -2.0, 2.0, methode="gewicht"))
print("Gauss [0, 1]:", ch.cheb_integral_bestimmt(c_gauss, -2.0, 2.0, x1=0.0, x2=1.0))

# 1 / (1 + x^2) auf [0, 1] = pi/4 (Integrationsmatrix)
c_rat = ch.cheb_analyse(lambda x: 1.0 / (1.0 + x**2), 0.0, 1.0, 30)
print("pi/4:", ch.cheb_integral_bestimmt(c_rat, 0.0, 1.0, methode="matrix"))

# x * ln(x) auf [1, e] (Clenshaw-Curtis)
c_xlnx = ch.cheb_analyse_lobatto(lambda x: x * np.log(x), 1.0, np.e, 24)
print("x*ln(x):", ch.cheb_integral_bestimmt(c_xlnx, 1.0, np.e, methode="clenshaw_curtis"))

# cos(3x) * e^(-x/2) auf [0, 2*pi]
c_osc = ch.cheb_analyse(lambda x: np.cos(3.0 * x) * np.exp(-0.5 * x), 0.0, 2.0 * np.pi, 40)
print("oszillierend:", ch.cheb_integral_bestimmt(c_osc, 0.0, 2.0 * np.pi, methode="gewicht"))

# Runge-Funktion auf [-1, 1]
c_runge = ch.cheb_analyse(lambda x: 1.0 / (1.0 + 25.0 * x**2), -1.0, 1.0, 80)
print("Runge:", ch.cheb_integral_bestimmt(c_runge, -1.0, 1.0, methode="gewicht"))


#  Hochpräzisions-Nullstellen (NTT + Householder)
# T_2(t) = 2t^2 - 1 = 0
a_t2 = np.array([0.0, 0.0, 1.0])
print("T_2:", ch.eigenvals_ntt_cheb(a_t2, stellen=50, puffer=20, methode="householder"))

#  Eingeschlossene Fläche: Parabel und Gerade
# f(x) = 4 - x^2, g(x) = x + 2  (exakt: 9/2 = 4.5)
h = lambda x: (4.0 - x**2) - (x + 2.0)
w = ch.nullstellen_subdivision(h, -3.0, 3.0)
bil = ch.cheb_flächenbilanz_funktion(h, w[0], w[-1], N=16)
print("Schnittpunkte:", w, "Fläche:", bil.gesamt_fläche)


#  Eingeschlossene Fläche: zwei gleiche Teilflächen
# f(x) = x^3, g(x) = x  (exakt: netto 0, gesamt 0.5)
h = lambda x: x**3 - x
w = ch.nullstellen_subdivision(h, -2.0, 2.0)
bil = ch.cheb_flächenbilanz_funktion(h, w[0], w[-1], N=16)
print("Schnittpunkte:", w, "netto:", bil.netto_fläche, "gesamt:", bil.gesamt_fläche)


#  Eingeschlossene Fläche: asymmetrische Teilflächen (Polynom)
# p(x) = (x + 1) * (x - 0.2) * (x - 1) = x^3 - 0.2x^2 - x + 0.2
c_asym = ch.potenz_zu_cheb([0.2, -1.0, -0.2, 1.0])
bil = ch.cheb_flächenbilanz(c_asym, a=-1.0, b=1.0)
print("innen:", bil.nullstellen, "netto:", bil.netto_fläche, "gesamt:", bil.gesamt_fläche)


#  Eingeschlossene Fläche: sin(x) und cos(x)
# zwischen den Schnittpunkten pi/4 und 5*pi/4  (exakt: 2*sqrt(2))
h = lambda x: np.sin(x) - np.cos(x)
w = ch.nullstellen_subdivision(h, 0.0, 2.0 * np.pi)
bil = ch.cheb_flächenbilanz_funktion(h, w[0], w[-1], N=32)
print("Schnittpunkte:", w, "Fläche:", bil.gesamt_fläche)


#  Eingeschlossene Fläche: sin(x) und 0.5x
h = lambda x: np.sin(x) - 0.5 * x
w = ch.nullstellen_subdivision(h, -np.pi, np.pi)
bil = ch.cheb_flächenbilanz_funktion(h, w[0], w[-1], N=32)
print("Schnittpunkte:", w, "netto:", bil.netto_fläche, "gesamt:", bil.gesamt_fläche)


#  Eingeschlossene Fläche: Glockenkurve und Gerade
# f(x) = e^(-x^2), g(x) = 0.5
h = lambda x: np.exp(-x**2) - 0.5
w = ch.nullstellen_subdivision(h, -2.0, 2.0)
bil = ch.cheb_flächenbilanz_funktion(h, w[0], w[-1], N=32)
print("Schnittpunkte:", w, "netto:", bil.netto_fläche, "gesamt:", bil.gesamt_fläche)


print("=" * 78)
print("  3: PI BERECHNEN - KOMPLETT OHNE PI ALS EINGABE (60 STELLEN)")
print("=" * 78)
for label, fn in [
    ("Newton-sin", ch.pi_newton_sin_ntt),
    ("Ramanujan ", ch.pi_ramanujan_ntt),
    ("Chudnovsky", ch.pi_chudnovsky_ntt),
]:
    val, count = fn(60)
    print(f"{label} ({count:2d}): {val}")
print(f"BBP Hex ab Stelle 0  : {ch.bbp_hex_digit_pi(0)}  (Ref: 243F6A88)")
print(f"BBP Hex ab Stelle 10 : {ch.bbp_hex_digit_pi(10)}")

print("\n" + "=" * 78)
print("  4: POWER-MATRIX, EXAKTE REIHEN & GEWICHTSVEKTOR T")
print("=" * 78)
P = ch.cheb_zu_potenz_matrix(6)
Q = ch.potenz_zu_cheb_matrix(6)
print(f"Roundtrip ||P @ Q - I||_inf   : {np.max(np.abs(P @ Q - np.eye(6))):.2e}")
print(f"Gewichtsvektor w_T (N=6)      : {np.round(ch.cheb_gewichtsvektor_T(6), 6)}")

cheb_dict = ch.baue_cheb_dict(N=16)
t_test = 0.35
print(f"Check sin(0.35) Fehler        : {abs(ch.clenshaw_eval(cheb_dict['sin(x)'], t_test) - np.sin(t_test)):.2e}")
print(f"Check ln(t+2) bei t=0.35 Err  : {abs(ch.clenshaw_eval(cheb_dict['ln(t+2)'], t_test) - np.log(t_test + 2.0)):.2e}")
print(f"Check sqrt(t+2) t=0.35 Err    : {abs(ch.clenshaw_eval(cheb_dict['sqrt(t+2)'], t_test) - np.sqrt(t_test + 2.0)):.2e}")

# Exaktes NTT-Integral: int_{-1}^1 exp(t) dt = e - 1/e
a_exp_int = ch.cheb_reihe_ntt("exp(x)", N=30, gesamt_stellen=50)
print(f"Exaktes NTT-Integral exp(t)   : {ch.cheb_integral_ntt(a_exp_int, 50)}")

print("\n" + "=" * 78)
print("  5: COLLEAGUE-VARIANTEN, SUBDIVISION & NTT-HOUSEHOLDER")
print("=" * 78)
# 1) Vergleich Colleague / Balanced / Companion auf T_3(t)
a_t3 = np.array([0.0, 0.0, 0.0, 1.0])
for m in ("colleague", "balanced", "companion_power"):
    erg = ch.nullstellen_colleague(a_t3, methode=m)
    print(f"T3 [{m:15s}] : {np.round(erg.wurzeln_reell, 12)} | maxRes={np.max(erg.residuen):.2e}")

# 2) Doppelwurzel-Test: (t - 0.3)^2 * (t + 0.7)
a_doppel = ch.cheb_mul(ch.cheb_mul([-0.3, 1.0], [-0.3, 1.0]), [0.7, 1.0])
erg_d = ch.nullstellen_colleague(a_doppel, methode="balanced", verfeiner_methode="mod_newton")
print(f"Doppelwurzel (mod_newton)     : {np.round(erg_d.wurzeln_reell, 12)}")

# 3) Viele Nullstellen: sin(x) auf [-10, 10] via Subdivision
w_sin = ch.nullstellen_subdivision(np.sin, -10.0, 10.0)
print(f"Subdivision sin(x) [-10, 10]  : {len(w_sin)} Nullstellen -> {np.round(w_sin, 8)}")

# 4) 60-stellige exakte Nullstellen via NTT + Householder (4. Ordnung)
w60 = ch.eigenvals_ntt_cheb(a_t3, stellen=60, methode="householder")
print("NTT + Householder T_3(t) (60 Stellen):")
for w in w60:
    print(f"  {w}")

# weitere tests
p1 = np.polynomial.polynomial.polymul([1.0, 0.0, 1.0], [0.25, -1.0, 1.0])
p_monom = np.polynomial.polynomial.polymul(p1, [0.8, 1.0])
c_poly = ch.potenz_zu_cheb(p_monom)
erg = ch.nullstellen_colleague(c_poly, a=-1.0, b=1.0, verfeiner_methode="mod_newton", merge_tol=1e-7)
assert any(np.isclose(erg.wurzeln_reell, -0.8, atol=1e-6))
assert any(np.isclose(erg.wurzeln_reell, 0.5, atol=1e-5))

c_rat = ch.cheb_analyse(lambda x: 1.0 / (1.0 + x**2), 0.0, 1.0, 30)
val_pi4 = ch.cheb_integral_bestimmt(c_rat, 0.0, 1.0, methode="matrix")
assert np.isclose(val_pi4, np.pi / 4.0, rtol=1e-12)
