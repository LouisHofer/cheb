# NTT & Nullstellensuche von Hand

Diese Anleitung zeigt dir Schritt für Schritt, wie du jeden Teil deines Python-Skripts **komplett von Hand auf Papier** nachrechnest – anhand deines Beispielpolynoms:

$$
P(x) = 1 + 2x + 3x^2 \quad (\text{Koeffizienten } c = [1, 2, 3])
$$

---

* **Was du tust:** Zähle, wie viele Koeffizienten dein Polynom hat, und runde auf die nächste Zweierpotenz ($1, 2, 4, 8, 16, \dots$) auf.
* **Rechnung:** `len([1, 2, 3]) = 3`. Die nächste Zweierpotenz $\ge 3$ ist **$N = 4$**.
* **Was du tust:** Nimm den größten Koeffizienten ($3$) und suche die nächste **Primzahl**, die sich als $k \cdot N + 1$ schreiben lässt (also muss $p - 1$ durch $N = 4$ teilbar sein).
* **Rechnung:**

  * $k = 1$: $1 \cdot 4 + 1 = 5$. Ist $5 > 3$? **Ja.** Ist $5$ eine Primzahl? **Ja.**
  * Ergebnis: **$p = 5$**.
* *Merke:* Ab jetzt rechnest du **alles** nur noch modulo $5$ – du teilst jedes Ergebnis durch $5$ und behältst nur den **Rest**.
* **Was du tust:** Du suchst eine Zahl $\omega \in \{2, 3, 4\}$, die mit $N = 4$ potenziert wieder $1$ ergibt – aber *nicht* schon vorher (bei $\omega^2$).
* **Rechnung (durchprobieren):**

  * Test $\omega = 2$:
    * $2^1 = 2 \pmod 5$
    * $2^2 = 4 \pmod 5$ (noch nicht $1$ – gut!)
    * $2^3 = 8 \equiv 3 \pmod 5$
    * $2^4 = 16 \equiv 1 \pmod 5$ (Treffer!)
  * Ergebnis: **$\omega = 2$**.
  * Deine $4$ Testpunkte (`points`) sind genau diese Potenzen: **$[1, 2, 4, 3]$** (weil $2^0=1, 2^1=2, 2^2=4, 2^3=3$).

### Schritt 4: Auswerten mit Horner (`ntt_via_horner`)

* **Was du tust:** Setze jeden deiner $4$ Testpunkte $[1, 2, 4, 3]$ in $P(x) = ((3 \cdot x + 2) \cdot x + 1) \pmod 5$ ein. *(Horner heißt einfach: von hinten nach vorne immer „mal $x$, plus nächster Koeffizient“.)*
* **Rechnung:**
  * Für $x = 1$: $3 \cdot 1 + 2 = 5 \equiv 0 \pmod 5 \;\rightarrow\; 0 \cdot 1 + 1 = \mathbf{1}$
  * Für $x = 2$: $3 \cdot 2 + 2 = 8 \equiv 3 \pmod 5 \;\rightarrow\; 3 \cdot 2 + 1 = 7 \equiv \mathbf{2}$
  * Für $x = 4$: $3 \cdot 4 + 2 = 14 \equiv 4 \pmod 5 \;\rightarrow\; 4 \cdot 4 + 1 = 17 \equiv \mathbf{2}$
  * Für $x = 3$: $3 \cdot 3 + 2 = 11 \equiv 1 \pmod 5 \;\rightarrow\; 1 \cdot 3 + 1 = \mathbf{4}$
* Ergebnis (`values`): **$[1, 2, 2, 4]$**.

### Schritt 5: Nullstellen ablesen

* **Was du tust:** Steht irgendwo in `values` eine **`0`**? Wenn ja, ist der zugehörige Punkt eine Nullstelle. Vergiss nicht, auch $x = 0$ zu prüfen ($P(0) = c[0] = 1 \neq 0$).
* **Ergebnis:** Keine `0` dabei $\rightarrow$ **keine Nullstellen in $\mathbb{F}_5$ (`[]`)**.

### Schritt 6: Zurückrechnen mit der iNTT (`inverse_ntt`)

* **Was du tust:** Um zu beweisen, dass du dich in Schritt 4 nicht verrechnet hast, holst du aus `values = [1, 2, 2, 4]` deine Koeffizienten $[1, 2, 3, 0]$ zurück.
* Du brauchst zwei modulare Inverse modulo $5$:

  * **$N^{-1} \bmod 5$:** Welche Zahl mal $4$ gibt Rest $1$? $\rightarrow 4 \cdot 4 = 16 \equiv 1$, also **$N^{-1} = 4$**.
  * **$\omega^{-1} \bmod 5$:** Welche Zahl mal $2$ gibt Rest $1$? $\rightarrow 2 \cdot 3 = 6 \equiv 1$, also **$\omega^{-1} = 3$**.
* **Rechnung für jeden Koeffizienten:**

  $$
  c_i = \left(\sum_{j=0}^{3} \text{values}[j] \cdot (\omega^{-1})^{i \cdot j}\right) \cdot N^{-1} \pmod 5
  $$

  * **$c_0$ ($i=0$):** $(1+2+2+4) \cdot 4 = 9 \cdot 4 = 36 \equiv \mathbf{1} \pmod 5$
  * **$c_1$ ($i=1$):** Potenzen von $\omega^{-1}=3$ sind $[1, 3, 4, 2]$.

    $$
    (1\cdot 1 + 2\cdot 3 + 2\cdot 4 + 4\cdot 2) \cdot 4 = (1+6+8+8)\cdot 4 = 23 \cdot 4 = 92 \equiv \mathbf{2} \pmod 5
    $$
  * **$c_2$ ($i=2$):** Potenzen von $3^2 \equiv 4$ sind $[1, 4, 1, 4]$.

    $$
    (1\cdot 1 + 2\cdot 4 + 2\cdot 1 + 4\cdot 4) \cdot 4 = (1+8+2+16)\cdot 4 = 27 \cdot 4 = 108 \equiv \mathbf{3} \pmod 5
    $$
* **Ergebnis:** **`[1, 2, 3]`** – stimmt exakt mit deinem Startpolynom überein!

---

Da $1 + 2x + 3x^2$ in $\mathbb{F}_5$ keine Nullstelle hat, erweiterst du dasselbe Feld $\mathbb{F}_5$ auf $\mathbb{F}_{5^2}$.

1. **Nicht-Quadrat $r$ wählen (`find_non_residue`):**

   * Die Quadrate modulo $5$ sind nur $\{0, 1, 4\}$. Die Zahl **$r = 2$** ist kein Quadrat.
   * Du definierst deshalb eine künstliche Einheit $i$ mit **$i^2 \equiv 2 \pmod 5$**. Jede Zahl in $\mathbb{F}_{5^2}$ hat nun die Form $a + b \cdot i$.
2. **Nullstellen mit der Mitternachtsformel (abc-Formel) modulo $5$:**

   * $a_{\text{quad}} = 3, \; b_{\text{quad}} = 2, \; c_{\text{quad}} = 1$.
   * Diskriminante: $D = b^2 - 4ac = 2^2 - 4 \cdot 3 \cdot 1 = 4 - 12 = -8 \equiv 2 \pmod 5$.
   * Wurzel aus $D = 2$: Da wir $i^2 \equiv 2$ festgelegt haben, ist $\sqrt{2} = \pm i$.
   * Nenner: $2a = 6 \equiv 1 \pmod 5$ (das Inverse von $1$ ist einfach $1$).
   * Einsetzen:

     $$
     x_{1,2} = \frac{-2 \pm i}{1} = -2 \pm i \equiv 3 \pm i \pmod 5
     $$
   * In Tupel-Schreibweise `(a, b)`: **`(3, 1)`** ($3 + i \equiv -2 + i$) und **`(3, 4)`** ($3 + 4i \equiv -2 - i$).
3. **Probe durch Einsetzen in $1 + 2x + 3x^2 \pmod 5$:**

   * Für $x = -2 + i$:
     * c.
     * $1 + 2(-2 + i) + 3(1 + i) = 1 - 4 + 2i + 3 + 3i = 0 + 5i \equiv \mathbf{0 + 0i} \pmod 5$.
   * Für $x = -2 - i$:
     * $x^2 = (-2 - i)^2 = 4 + 4i + i^2 = 4 + 4i + 2 = 6 + 4i \equiv 1 + 4i \pmod 5$.
     * $1 + 2(-2 - i) + 3(1 + 4i) = 1 - 4 - 2i + 3 + 12i = 0 + 10i \equiv \mathbf{0 + 0i} \pmod 5$.

---

## Rezept 3: Echte komplexe Nullstellen (`durand_kerner`)

Für echte Fließkommazahlen in $\mathbb{C}$ machst du das auf Papier genau in 3 Schritten:

1. **Normieren:** Teile alle Koeffizienten durch den höchsten ($3$), damit vor $x^2$ eine $1$ steht:

   $$
   P_{\text{norm}}(x) = x^2 + \frac{2}{3}x + \frac{1}{3}
   $$
2. **Zwei Startwerte raten:** Nimm z. B. $z_0 = 1$ und $z_1 = 0.4 + 0.9i$ (etwas schief in der Ebene, nie genau symmetrisch).
3. **Verbessern (iterativ wiederholen):**

   $$
   z_0^{\text{neu}} = z_0 - \frac{P_{\text{norm}}(z_0)}{z_0 - z_1}, \qquad z_1^{\text{neu}} = z_1 - \frac{P_{\text{norm}}(z_1)}{z_1 - z_0}
   $$

   Nach wenigen Runden wandern $z_0$ und $z_1$ automatisch auf die echten Lösungen:

   $$
   x_{1,2} = -\frac{1}{3} \pm i\frac{\sqrt{2}}{3} \approx -0.33333333 \pm 0.47140452i
   $$
