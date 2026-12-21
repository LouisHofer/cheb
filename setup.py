import sys
from setuptools import Extension, setup
from Cython.Build import cythonize
import numpy as np

if sys.platform == "win32":
    extra_compile_args = ["/O2", "/openmp"]
    extra_link_args = []
else:
    extra_compile_args = ["-O3", "-fopenmp"]
    extra_link_args = ["-fopenmp"]

extensions = [
    Extension(
        name="cheb",
        sources=["cheb.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    )
]

setup(
    name="cheb",
    ext_modules=cythonize(
        extensions,
        force=True,
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
            "initializedcheck": False,
        },
    ),
)
