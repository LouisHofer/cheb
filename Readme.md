Dies ist eine geschriebene Library um mittels ntt thschebyscheff

use
pip install cython numpy

winget install --id Microsoft.VisualStudio.2022.BuildTools --exact --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"

python setup.py build_ext --inplace

`python -c "import cheblib; print('Cython aktiv:', cheblib._HAS_CYTHON)"`
