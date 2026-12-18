'''
folgendes Skript wurde im python mit terminal: python ntt_cheb.py   ausgeführt und gibt so alle lösungen aus
'''

import math
import numpy as np

# Primzahlen und primitive Wurzeln für NTT (Number Theoretic Transform)
PRIMES = [
    (998244353, 3),   # 119 * 2^23 + 1
    (1004535809, 3),  # 479 * 2^21 + 1
    (469762049, 3),   #   7 * 2^26 + 1
]

def ntt(a, mod, g, invert=False):
    """Number Theoretic Transform (NTT) im Galois-Feld F_mod."""
    n = len(a)
    if n == 1:
        return a

    gerade = ntt(a[0::2], mod, g, invert)
    ungerade = ntt(a[1::2], mod, g, invert)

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

    return res


def poly_mult_mod(a, b, mod, g):
    """Multipliziert zwei Ziffern-Vektoren a und b exakt modulo mod via NTT."""
    n = 1
    while n < len(a) + len(b):
        n *= 2
    fa = ntt(a + [0] * (n - len(a)), mod, g)
    fb = ntt(b + [0] * (n - len(b)), mod, g)
    fc = [(fa[i] * fb[i]) % mod for i in range(n)]
    c = ntt(fc, mod, g, invert=True)
    inv_n = pow(n, mod - 2, mod)
    return [(x * inv_n) % mod for x in c[:len(a) + len(b) - 1]]


def crt(reste, module):
    """Chinesischer Restsatz: Setzt die exakten Koeffizienten aus den 3 Galois-Feldern zusammen."""
    M = 1
    for m in module:
        M *= m
    summe = 0
    for r_i, m_i in zip(reste, module):
        M_i = M // m_i
        summe = (summe + r_i * M_i * pow(M_i, -1, m_i)) % M
    return summe


def ntt_crt_mult_festkomma(x_int, y_int, stellen):
    """Multipliziert zwei skalierte Festkommazahlen (x * 10^stellen) via NTT + CRT."""
    if x_int == 0 or y_int == 0:
        return 0

    def zu_vektor(val):
        v = []
        while val > 0:
            v.append(val % 1000)  # Basis 1000: 3 Ziffern pro Vektor-Eintrag
            val //= 1000
        return v

    a = zu_vektor(abs(x_int))
    b = zu_vektor(abs(y_int))

    module = [p for p, _ in PRIMES]
    felder = [poly_mult_mod(a, b, p, g) for p, g in PRIMES]
    länge = len(felder[0])
    gefaltet = [crt([feld[i] for feld in felder], module) for i in range(länge)]

    # Überträge in Basis 1000 auflösen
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


def ntt_crt_pow_festkomma(x_int, exp, stellen):
    """Berechnet x^exp in O(log exp) Schritten via binärer Exponentiation + NTT/CRT."""
    EINS = 10 ** stellen
    if exp == 0:
        return EINS
    if exp == 1:
        return x_int

    ergebnis = EINS
    basis = x_int
    while exp > 0:
        if exp % 2 == 1:
            ergebnis = ntt_crt_mult_festkomma(ergebnis, basis, stellen)
        basis = ntt_crt_mult_festkomma(basis, basis, stellen)
        exp //= 2
    return ergebnis


def zu_festkomma(wert, gesamt_stellen):
    """Wandelt int, float, NumPy-Skalare oder Dezimal-Strings (inkl. e-Notation) in Festkomma-int um."""
    EINS = 10 ** gesamt_stellen
    if isinstance(wert, int) and not isinstance(wert, bool):
        return wert * EINS
    s = str(wert).strip().lower()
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
        return vz * int(ziffern) * (10 ** shift)
    return vz * (int(ziffern) // (10 ** (-shift)))

def format_festkomma(val_int, stellen, puffer):
    """Schneidet den Puffer Richtung 0 ab und formatiert als Dezimal-String."""
    val = abs(val_int) // (10 ** puffer)
    vz = "-" if val_int < 0 and val != 0 else ""
    s = str(val).zfill(stellen + 1)
    return vz + s[:-stellen] + "." + s[-stellen:]

def newton_rhapbson_tschebyschow_ntt(c, e, x0=None, stellen=100, max_iter=100):
    puffer = 20
    gesamt_stellen = stellen + puffer
    EINS = 10 ** gesamt_stellen
    tol = 10 ** puffer

    # NumPy-Floats / Strings / ints sauber in reine Python-ints umwandeln
    c_int = [zu_festkomma(val, gesamt_stellen) for val in c]
    e_int = [int(exp) for exp in e]
    edx = [exp - 1 for exp in e_int]
    edxdx = [exp - 2 for exp in e_int]
    cdx_int = [coeff * exp for coeff, exp in zip(c_int, e_int)]
    cdxdx_int = [coeff * exp for coeff, exp in zip(cdx_int, edx)]

    if x0 is None:
        zählermax = max(abs(val) for val in c_int[1:])
        nennermax = abs(c_int[0])
        x = (zählermax * EINS) // nennermax
    else:
        x = zu_festkomma(x0, gesamt_stellen)

    for schritt_nr in range(1, max_iter + 1):
        fx   = sum(ntt_crt_mult_festkomma(val, ntt_crt_pow_festkomma(x, exp, gesamt_stellen), gesamt_stellen)
                   for val, exp in zip(c_int, e_int) if val != 0)
        fpx  = sum(ntt_crt_mult_festkomma(val, ntt_crt_pow_festkomma(x, exp, gesamt_stellen), gesamt_stellen)
                   for val, exp in zip(cdx_int, edx) if val != 0 and exp >= 0)
        fppx = sum(ntt_crt_mult_festkomma(val, ntt_crt_pow_festkomma(x, exp, gesamt_stellen), gesamt_stellen)
                   for val, exp in zip(cdxdx_int, edxdx) if val != 0 and exp >= 0)

        if fpx == 0:
            break

        u = (fx * EINS) // fpx
        u2 = ntt_crt_mult_festkomma(u, u, gesamt_stellen)
        korrektur = (fppx * u2) // (2 * fpx)

        if 2 * abs(korrektur) < abs(u):
            x_neu = x - u - korrektur
        else:
            x_neu = x - u

        diff = abs(x_neu - x)
        genaue_stellen = max(0, gesamt_stellen - len(str(diff))) if diff > 0 else stellen
        print(f"Iteration {schritt_nr:2d}: ~{min(stellen, genaue_stellen):3d} genaue Nachkommastellen")

        if diff < tol:
            x = x_neu
            break
        x = x_neu

    return format_festkomma(x, stellen, puffer)


# NTT-Funktionen für sin, cos, tan, exp, ln, log
def exp_ntt(x_int, gesamt_stellen):
    """Berechnet exp(x) im Festkommaformat."""
    EINS = 10 ** gesamt_stellen
    if x_int == 0:
        return EINS
    negativ = x_int < 0
    r = abs(x_int)

    k = 0
    while r > EINS // 100:
        r = r // 2
        k += 1

    summe = EINS
    term = EINS
    m = 1
    while term != 0:
        term = ntt_crt_mult_festkomma(term, r, gesamt_stellen) // m
        summe += term
        m += 1

    for _ in range(k):
        summe = ntt_crt_mult_festkomma(summe, summe, gesamt_stellen)

    return (EINS * EINS) // summe if negativ else summe

def sin_cos_ntt(x_int, gesamt_stellen):
    """Berechnet (sin(x), cos(x)) im Festkommaformat."""
    EINS = 10 ** gesamt_stellen
    if x_int == 0:
        return 0, EINS
    negativ = x_int < 0
    r = abs(x_int)

    k = 0
    while r > EINS // 100:
        r = r // 2
        k += 1

    r2 = ntt_crt_mult_festkomma(r, r, gesamt_stellen)
    cos_v, term_c = EINS, EINS
    sin_v, term_s = r, r
    m = 1
    while term_c != 0 or term_s != 0:
        if term_c != 0:
            term_c = -ntt_crt_mult_festkomma(term_c, r2, gesamt_stellen) // ((2 * m - 1) * (2 * m))
            cos_v += term_c
        if term_s != 0:
            term_s = -ntt_crt_mult_festkomma(term_s, r2, gesamt_stellen) // ((2 * m) * (2 * m + 1))
            sin_v += term_s
        m += 1

    for _ in range(k):
        cos_neu = (ntt_crt_mult_festkomma(cos_v, cos_v, gesamt_stellen)
                   - ntt_crt_mult_festkomma(sin_v, sin_v, gesamt_stellen))
        sin_neu = 2 * ntt_crt_mult_festkomma(sin_v, cos_v, gesamt_stellen)
        cos_v, sin_v = cos_neu, sin_neu

    return (-sin_v if negativ else sin_v), cos_v

def sin_ntt(x_int, gesamt_stellen):
    """Berechnet sin(x) im Festkommaformat."""
    EINS = 10 ** gesamt_stellen
    if x_int == 0:
        return 0
    negativ = x_int < 0
    r = abs(x_int)

    k = 0
    while r > EINS // 100:
        r = r // 3
        k += 1

    r2 = ntt_crt_mult_festkomma(r, r, gesamt_stellen)
    sin_v = r
    term = r
    m = 1
    while term != 0:
        term = -ntt_crt_mult_festkomma(term, r2, gesamt_stellen) // ((2 * m) * (2 * m + 1))
        sin_v += term
        m += 1

    for _ in range(k):
        s2 = ntt_crt_mult_festkomma(sin_v, sin_v, gesamt_stellen)
        s3 = ntt_crt_mult_festkomma(s2, sin_v, gesamt_stellen)
        sin_v = 3 * sin_v - 4 * s3

    return -sin_v if negativ else sin_v

def cos_ntt(x_int, gesamt_stellen):
    """Berechnet cos(x) im Festkommaformat."""
    EINS = 10 ** gesamt_stellen
    if x_int == 0:
        return EINS
    r = abs(x_int)

    k = 0
    while r > EINS // 100:
        r = r // 2
        k += 1

    r2 = ntt_crt_mult_festkomma(r, r, gesamt_stellen)
    cos_v = EINS
    term = EINS
    m = 1
    while term != 0:
        term = -ntt_crt_mult_festkomma(term, r2, gesamt_stellen) // ((2 * m - 1) * (2 * m))
        cos_v += term
        m += 1

    for _ in range(k):
        cos_v = 2 * ntt_crt_mult_festkomma(cos_v, cos_v, gesamt_stellen) - EINS

    return cos_v

def tan_ntt(x_int, gesamt_stellen):
    """Berechnet tan(x) im Festkommaformat."""
    EINS = 10 ** gesamt_stellen
    sin_v, cos_v = sin_cos_ntt(x_int, gesamt_stellen)
    if cos_v == 0:
        raise ZeroDivisionError("tan(x): Polstelle (cos(x) = 0).")
    return (sin_v * EINS) // cos_v

def _artanh_ntt(t_int, gesamt_stellen):
    """Berechnet artanh(t) im Festkommaformat."""
    t2 = ntt_crt_mult_festkomma(t_int, t_int, gesamt_stellen)
    potenz = t_int
    summe = t_int
    ungerade = 3
    while True:
        potenz = ntt_crt_mult_festkomma(potenz, t2, gesamt_stellen)
        beitrag = potenz // ungerade
        if beitrag == 0:
            break
        summe += beitrag
        ungerade += 2
    return summe


def ln_ntt(x_int, gesamt_stellen):
    """Berechnet ln(x) im Festkommaformat."""
    if x_int <= 0:
        raise ValueError("ln(x) ist nur für x > 0 definiert.")
    EINS = 10 ** gesamt_stellen
    if x_int == EINS:
        return 0

    m = x_int
    k = 0
    while m > (3 * EINS) // 2:      # m <= 1.5
        m //= 2
        k += 1
    while m < (3 * EINS) // 4:      # m >= 0.75
        m *= 2
        k -= 1

    t = ((m - EINS) * EINS) // (m + EINS)
    ln_m = 2 * _artanh_ntt(t, gesamt_stellen)

    if k != 0:
        ln_2 = 2 * _artanh_ntt(EINS // 3, gesamt_stellen)
        return ln_m + k * ln_2
    return ln_m


def log_ntt(x_int, basis_int, gesamt_stellen):
    """Berechnet log_b(x) im Festkommaformat."""
    EINS = 10 ** gesamt_stellen
    return (ln_ntt(x_int, gesamt_stellen) * EINS) // ln_ntt(basis_int, gesamt_stellen)


# DCT- / Tschebyscheff-Transformation

def cheb_analyse(f, a, b, N):
    """Tastet f an den N Tschebyscheff-Stützstellen auf [a, b] ab -> [a0..a_{N-1}]."""
    C = np.zeros((N, N), dtype=float)
    x_pts = np.zeros(N, dtype=float)
    for k in range(N):
        theta = np.pi * (2 * k + 1) / (2 * N)
        t_k = np.cos(theta)
        x_pts[k] = 0.5 * (a + b) + 0.5 * (b - a) * t_k
        C[0, k] = 1.0 / N
        for n in range(1, N):
            C[n, k] = (2.0 / N) * np.cos(n * theta)
    f_vals = np.array([f(x) for x in x_pts], dtype=float)
    return C @ f_vals


def cheb_faltung(a_cheb, b_cheb):
    """Multiplikation zweier Funktionen im Tschebyscheff-Raum."""
    m, n = len(a_cheb), len(b_cheb)
    res = np.zeros(m + n - 1, dtype=float)
    for i in range(m):
        for j in range(n):
            p = 0.5 * a_cheb[i] * b_cheb[j]
            res[i + j] += p
            res[abs(i - j)] += p
    return res


def cheb_zu_potenz_matrix(N):
    """Allgemeine NxN-Matrix: [a0..a_{N-1}] -> Potenzen [t^{N-1}..t^0]."""
    T = np.zeros((N, N), dtype=float)
    T[N - 1, 0] = 1.0
    if N > 1:
        T[N - 2, 1] = 1.0
    for n in range(2, N):
        T[:N - 1, n] = 2.0 * T[1:N, n - 1]
        T[:, n] -= T[:, n - 2]
    return T


def shift_matrix_t_zu_x(N, a, b):
    """Optional: Binomial-/Pascal-Matrix wandelt Potenzen in t direkt in Potenzen in x um."""
    alpha = 2.0 / (b - a)
    beta = -(a + b) / (b - a)
    S = np.zeros((N, N), dtype=float)
    for j in range(N):
        deg = N - 1 - j
        for k in range(deg + 1):
            S[N - 1 - k, j] = math.comb(deg, k) * (alpha ** k) * (beta ** (deg - k))
    return S


def ntt_als_float(ntt_fn, stellen=30):
    """Wrapper, damit NTT-Funktionen in float-basierten cheb_analyse() laufen."""
    skala = 10 ** stellen
    return lambda x: ntt_fn(zu_festkomma(f"{x:.17g}", stellen), stellen) / skala


def x_zu_t(x, a, b):
    """Konvertiert x-Wert auf dem Intervall [a, b] in t-Wert in [-1, 1]."""
    return (2.0 * x - (a + b)) / (b - a)


def t_zu_x(t, a, b):
    """Konvertiert t-Wert in [-1, 1] in x-Wert auf dem Intervall [a, b]."""
    return 0.5 * (a + b) + 0.5 * (b - a) * t


def funktion_zu_polynom(f, a, b, N=16, mult_mit_x=False, offset=0.0):
    """Wandelt f(x) (optional x * f(x) + offset) auf [a, b] in (c_t, e_t) um."""
    a_f = cheb_analyse(f, a, b, N)
    if mult_mit_x:
        a_x = cheb_analyse(lambda x: x, a, b, 2)
        a_f = cheb_faltung(a_x, a_f)
    a_f[0] += offset
    M = len(a_f)
    c_t = cheb_zu_potenz_matrix(M) @ a_f
    e_t = np.arange(M - 1, -1, -1, dtype=float)
    return c_t, e_t

import numpy as np

def finde_startwert_in_t(c, e, punkte=200):
    ts = np.linspace(-1.0, 1.0, punkte)
    ws = sum(coeff * (ts ** exp) for coeff, exp in zip(c, e))

    exakt = np.where(ws == 0.0)[0]
    if len(exakt) > 0:
        return float(ts[exakt[0]])

    wechsel = np.where(ws[:-1] * ws[1:] < 0.0)[0]
    if len(wechsel) > 0:
        i = int(wechsel[0])
        return float(ts[i] - ws[i] * (ts[i + 1] - ts[i]) / (ws[i + 1] - ws[i]))

    return 0.0

# tests 
# sinus
a, b = -2 * np.pi, 2 * np.pi
c, e = funktion_zu_polynom(ntt_als_float(sin_ntt, 30), a, b, N=32)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print("Nullstelle sin (t):", nullstelle)
print(f"Nullstelle sin (x): {t_zu_x(float(nullstelle), a, b):.50f}")

# cosinus
a, b = -2 * np.pi, 2 * np.pi
c, e = funktion_zu_polynom(ntt_als_float(cos_ntt, 30), a, b, N=32)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print("Nullstelle cos (t):", nullstelle)
print(f"Nullstelle cos (x): {t_zu_x(float(nullstelle), a, b):.50f}")

# tangens 
a, b = -1.4, 1.4
c, e = funktion_zu_polynom(ntt_als_float(tan_ntt, 30), a, b, N=32)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print("Nullstelle tan (t):", nullstelle)
print(f"Nullstelle tan (x): {t_zu_x(float(nullstelle), a, b):.50f}")

# ln(x)  intervall muss positiv sein
a, b = 0.5, 4.0
c, e = funktion_zu_polynom(ntt_als_float(ln_ntt, 30), a, b, N=32)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print("Nullstelle ln (t):", nullstelle)
print(f"Nullstelle ln (x): {t_zu_x(float(nullstelle), a, b):.50f}")

# exp(x) hat keine reelle Nullstelle 
a, b = 0.0, 2.0
exp_f = ntt_als_float(exp_ntt, 30)
c, e = funktion_zu_polynom(lambda x: exp_f(x) - 3.0 * x, a, b, N=24)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print("Nullstelle e^x-3x (t):", nullstelle)
print(f"Nullstelle e^x-3x (x): {t_zu_x(float(nullstelle), a, b):.50f}")

# Direkte Polynome 
c, e = [1, 0, -2], [2, 1, 0]
print("Nullstelle x^2 - 2:", newton_rhapbson_tschebyschow_ntt(c, e, stellen=50))

c, e = [1, -4, 4], [2, 1, 0]
print("Nullstelle (x-2)^2:", newton_rhapbson_tschebyschow_ntt(c, e, stellen=50))

# Aufgaben
# x * log10(x) - 1
a, b = 0.5, 4.0
basis = 10
log10_ntt = lambda x_int, s: log_ntt(x_int, zu_festkomma(basis, s), s)
log10_f = ntt_als_float(log10_ntt, 30)
c, e = funktion_zu_polynom(lambda x: x * log10_f(x) - 1.0, a, b, N=24)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print(f"5.2.1 x*log10(x) - 1 (x): {t_zu_x(float(nullstelle), a, b):.50f}")

(# direktes Polynom, kein t_zu_x) x^3 + 7x - 9
c, e = [1, 7, -9], [3, 1, 0]
print("5.2.2 x^3 + 7x - 9:", newton_rhapbson_tschebyschow_ntt(c, e, stellen=50))

# 4 * cos(x) - 3*x
a, b = -2.0, 2.0
cos_f = ntt_als_float(cos_ntt, 30)
c, e = funktion_zu_polynom(lambda x: 4 * cos_f(x) - 3 * x, a, b, N=24)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print(f"5.2.3 4*cos(x) - 3*x (x): {t_zu_x(float(nullstelle), a, b):.50f}")

# tan(x) + sin(x) - 2*x
tan_f = ntt_als_float(tan_ntt, 30)
sin_f = ntt_als_float(sin_ntt, 30)
a, b = -1.4, 1.4
c, e = funktion_zu_polynom(lambda x: tan_f(x) + sin_f(x) - 2 * x, a, b, N=24)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print(f"5.2.4a tan+sin-2x (x): {t_zu_x(float(nullstelle), a, b):.50f}")

a, b = 4.0, 4.65
c, e = funktion_zu_polynom(lambda x: tan_f(x) + sin_f(x) - 2 * x, a, b, N=24)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print(f"5.2.4b tan+sin-2x (x): {t_zu_x(float(nullstelle), a, b):.50f}")

# x^x - 10^7.2
a, b = 6.0, 9.0
c, e = funktion_zu_polynom(lambda x: x**x - 10**7.2, a, b, N=24)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print(f"5.2.5 x^x - 10^7.2 (x): {t_zu_x(float(nullstelle), a, b):.50f}")

# exp(x) - 5x + 1.633
a, b = 0.0, 3.0
c, e = funktion_zu_polynom(lambda x: exp_f(x) - 5 * x + 1.633, a, b, N=24)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print(f"5.2.6 exp(x) - 5x + 1.633 (x): {t_zu_x(float(nullstelle), a, b):.50f}")

# Deflations-Helfer (statt nicht definiertem gauss_toeplitz)
from decimal import Decimal, getcontext

def deflation_reell_decimal(c, x1_str, prec=70):
    getcontext().prec = prec
    x1 = Decimal(str(x1_str))
    c_dec = [Decimal(str(val)) for val in c]
    q = [c_dec[0]]
    for coeff in c_dec[1:-1]:
        q.append(coeff + x1 * q[-1])
    rest = c_dec[-1] + x1 * q[-1]
    return q, rest

# (x^4 + 3x^2 - 2x - 12 = 0, 2 reelle + 2 komplexe Wurzeln)
c, e = [1, 0, 3, -2, -12], [4, 3, 2, 1, 0]
x1 = newton_rhapbson_tschebyschow_ntt(c, e, stellen=50)
q1, r1 = deflation_reell_decimal(c, x1)
x2 = newton_rhapbson_tschebyschow_ntt([str(v) for v in q1], [3, 2, 1, 0], x0=-1.5, stellen=50)
q2, r2 = deflation_reell_decimal(q1, x2)
print("5.2.7 x1 =", x1, "| rest =", f"{r1:.2e}")
print("5.2.7 x2 =", x2, "| rest =", f"{r2:.2e}")
print("5.2.7 Restpolynom (komplex):", [f"{float(v):.6f}" for v in q2])

#  (x^4 - 12x^3 + 45x^2 - 54x + 18 = 0, alle 4 reell)
c_cur = [1, -12, 45, -54, 18]
for nr in range(1, 5):
    e_cur = list(range(len(c_cur) - 1, -1, -1))
    xi = newton_rhapbson_tschebyschow_ntt([str(v) for v in c_cur], e_cur, stellen=50)
    print(f"5.2.8 x{nr} =", xi)
    if len(c_cur) > 2:
        c_cur, _ = deflation_reell_decimal(c_cur, xi)

# 2 * x + sin(x) - 2
a, b = 0.0, 2.0
c, e = funktion_zu_polynom(lambda x: 2 * x + sin_f(x) - 2.0, a, b, N=24)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print(f"5.2.9 2x + sin(x) - 2 (x): {t_zu_x(float(nullstelle), a, b):.50f}")

# x^(3/4) + 5x^(1/4) - 9 = 0 (Substitution u = x^(1/4) -> u^3 + 5u - 9 = 0, wegen int(exp) im Solver)
c, e = [1, 0, 5, -9], [3, 2, 1, 0]
u_str = newton_rhapbson_tschebyschow_ntt(c, e, stellen=50)
getcontext().prec = 70
print("x^(3/4)+5x^(1/4)-9:", str(Decimal(u_str) ** 4)[:52])

# 4x^4 + 3x^3 - 12x^2 - 23 = 0
c, e = [4, 3, -12, 0, -23], [4, 3, 2, 1, 0]
x1 = newton_rhapbson_tschebyschow_ntt(c, e, stellen=50)
q1, _ = deflation_reell_decimal(c, x1)
x2 = newton_rhapbson_tschebyschow_ntt([str(v) for v in q1], [3, 2, 1, 0], x0=-2.5, stellen=50)
print("x1 =", x1)
print("x2 =", x2)

# (x - 4.5)**0.5 + (x + 2.35)**(1/3) - 3.9292
a, b = 5.0, 10.0
c, e = funktion_zu_polynom(lambda x: (x - 4.5)**0.5 + (x + 2.35)**(1/3) - 3.9292, a, b, N=24)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print(f"(x): {t_zu_x(float(nullstelle), a, b):.50f}")

# x^4 - 9x^3 + 24.25x^2 - 25.5x + 9 = 0
c_cur = [1, -9, 24.25, -25.5, 9]
for nr in range(1, 5):
    e_cur = list(range(len(c_cur) - 1, -1, -1))
    xi = newton_rhapbson_tschebyschow_ntt([str(v) for v in c_cur], e_cur, stellen=50)
    print(f"x{nr} =", xi)
    if len(c_cur) > 2:
        c_cur, _ = deflation_reell_decimal(c_cur, xi)

# 3 * x + 2 * exp(2 * x) - 18
a, b = 0.0, 2.0
c, e = funktion_zu_polynom(lambda x: 3 * x + 2 * exp_f(2 * x) - 18.0, a, b, N=24)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print(f"(x): {t_zu_x(float(nullstelle), a, b):.50f}")

# x + log10(x^2) - 22.7429
a, b = 10.0, 25.0
c, e = funktion_zu_polynom(lambda x: x + log10_f(x**2) - 22.7429, a, b, N=24)
t0 = finde_startwert_in_t(c, e)
nullstelle = newton_rhapbson_tschebyschow_ntt(c, e, x0=t0, stellen=50)
print(f"(x): {t_zu_x(float(nullstelle), a, b):.50f}")

# sqrt(3)
print("sqrt(3):", newton_rhapbson_tschebyschow_ntt([1, 0, -3], [2, 1, 0], stellen=50))

# n-te Wurzel aus a
a_wurzel, n_wurzel = 5, 4
print(f"{n_wurzel}-te Wurzel aus {a_wurzel}:",
      newton_rhapbson_tschebyschow_ntt([1, -a_wurzel], [n_wurzel, 0], stellen=50))
