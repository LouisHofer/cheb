"""
Beispielskript für die Verwendung von cheblib.py (ohne DGL & DSP).
"""
import numpy as np
import cheblib as ch


# Globale Ausgabe aktivieren: zeigt Koeffizienten, Matrizen & Rechenschritte
# Stellenanzahl für Berechnungen setzen 
ch.AUSGABE = True
ch.stellen = 6000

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

