#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
setup.py – Build-Skript für ntt_cheb_kernel.pyx (Windows MSVC & Linux/macOS GCC/Clang).

Aufruf im Projektordner:
    python setup.py build_ext --inplace
"""
import sys
from setuptools import Extension, setup
from Cython.Build import cythonize

if sys.platform == "win32":
    compile_args = ["/O2", "/utf-8"]
else:
    compile_args = ["-O3"]

extensions = [
    Extension(
        name="ntt_cheb_kernel",
        sources=["ntt_cheb_kernel.pyx"],
        extra_compile_args=compile_args,
    )
]

setup(
    name="ntt_cheb_kernel",
    ext_modules=cythonize(
        extensions,
        compiler_directives={
            "language_level": 3,
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
        },
    ),
)
