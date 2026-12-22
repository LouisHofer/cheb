import numpy as np
import cheblib as ch

# Polynom: c[0] + c[1]*x + c[2]*x^2 = 1 + 2x + 3x^2
c = np.array([1, 2, 3]) # Koeffizienten des Polynoms
e = np.array([0, 1, 2]) # exponenten des Polynoms (entspricht den Potenzen von x)
N = ch.find_next_N(len(c)) # Ordnung der Einheitswurzel für die NTT, am besten eine Potenz von 2 und grösser als erwartete Nullstellenanzahl
p = ch.next_ntt_prime(c, N) # Nächste Primzahl größer als der größte Koeffizient des Polynoms
w = ch.find_nth_root_of_unity(p, N)     # N-te Einheitswurzel aus g ableiten

print(f"N-te Einheitswurzel w: {w}")
print(f"Primzahl p: {p}")
print(f"N-te Einheitswurzel w: {w}")
print(f"Ordnung N: {N}")
points, values = ch.ntt_via_horner(c, w, p, N) # Auswertung an allen Punkten != 0 in F_p
# diese Variante ermöglicht es nach allen Nullstellen die ein vielfaches der Einheitswurzel sind zu suchen (mit einem Schritt)
print(f"Punkte in F_{p}:", points)
print(f"Werte in F_{p}:", values)

nullstellen = ch.find_roots_from_ntt(c, points, values, p)
print(f"Nullstellen in F_{p}:", nullstellen) # im beispiel keine Nullstellen in F_p

# Verifikation mit iNTT (sollte [1, 2, 3, 0, 0, ...] ergeben) #damit weiss man ob p N w richtig gewählt wurden
reconstructed = ch.inverse_ntt(values, w, p)
print("Rekonstruierte Koeffizienten (iNTT):", reconstructed[:len(c)])
# alternative Nullstellenberechnung über Durand-Kerner und F_{p^2}
print(ch.durand_kerner([1, 2, 3])) # nullstellen des normierten Polynoms a = 1 / führender Koeffizient 1

# oder direkt komplexe Zahlen im Galois feld F_{p^2} suchen
c = [1, 2, 3]

N = ch.find_next_N(len(c)) # Ordnung der Einheitswurzel für die NTT, am besten eine Potenz von 2 und grösser als erwartete Nullstellenanzahl
p = ch.next_ntt_prime(c, N) # Nächste Primzahl größer als der größte Koeffizient des Polynoms
r = ch.find_non_residue(p)

roots = ch.find_roots_fp2([1, 2, 3], p=p, r=r)
print(roots)
# Die Ausgabe [(2, 1), (2, 6)] bedeutet, dass es zwei „komplexe“ Nullstellen im erweiterten Galoisfeld $\mathbb{F}_{p^2}$ gibt. Jedes Tupel (a, b) steht für die Zahl $a + b \cdot i$, wobei für dein gewähltes r

roots = ch.find_roots_fp2(c, p=p, r=r)
print(f"Nullstellen in F_{p}^2 (mit i^2 = {r} mod {p}):")
for root in roots:
    print(" ", ch.format_fp2_root(root, p))
    
# anderer Test
c = [-1, 2, 3] # x^3 + x^2 - 1  (absteigend sortiert)
N = ch.find_next_N(len(c))
p = ch.next_ntt_prime(c, N)
w = ch.find_nth_root_of_unity(p, N)

# Mit NTT Nullstellen finden in F_pM (KLASSICHER ANSATZ)
print(f"N-te Einheitswurzel w: {w}")
print(f"Primzahl p: {p}")
print(f"N-te Einheitswurzel w: {w}")
print(f"Ordnung N: {N}")
points, values = ch.ntt_via_horner(c, w, p, N) # Auswertung an allen Punkten != 0 in F_p
# diese Variante ermöglicht es nach allen Nullstellen die ein vielfaches der Einheitswurzel sind zu suchen (mit einem Schritt)
print(f"Punkte in F_{p}:", points)
#Punkte in F_5: [1 2 4 3]
print(f"Werte in F_{p}:", values)
# Werte in F_5: [4 0 0 2]

nullstellen = ch.find_roots_from_ntt(c, points, values, p)
print(f"Nullstellen in F_{p}:", nullstellen)
# Nullstellen in F_5: [2, 4]

# Fazit: 
# Man sieht schön dass mit der N-te einheizwurzel und mit Horner Auswertung dieser Punkte mittels modulo begrenzung (nächste Primzahl)
# die Nullstellen des Polynoms in F_p gefunden werden können. Dies ist besonders nützlich, wenn man die Nullstellen in einem endlichen Körper berechnen möchte, 
# ohne auf komplexe Zahlen zurückgreifen zu müssen. Auch hilft einem die modulo begrenzung nicht grosse multiplikationen ausführen zu müssen

