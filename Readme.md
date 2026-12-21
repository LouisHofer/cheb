# cheblib

Numerische Bibliothek in Python und Cython zur Berechnung von Nullstellen, Flächeninhalten (Integralen) sowie Tschebyschew-Polynomen und -Approximationen auf Basis von Number Theoretic Transforms (NTT) und erweiterten Newton-Raphson-Chebyshev-Verfahren

NTT-Kern: Modulare Faltungen und Polynomoperationen mit optionalem Cython-Backend.
Tschebyschew-Approximation: Auswertung, Koeffizienten und Colleague-/Companion-Ansätze für Nullstellen und Flächen.

## Installation (Windows / MSVC)

Python-Abhängigkeiten installieren:

use
pip install cython numpy

winget install --id Microsoft.VisualStudio.2022.BuildTools --exact --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"

python setup.py build_ext --inplace

python -c "import cheblib; print('Cython aktiv:', cheblib._HAS_CYTHON)"






