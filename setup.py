import os
import platform
import struct
import sys
from setuptools import Extension, find_packages, setup

MACHINE = platform.machine().lower()
# Un Python de 32 bits sobre un kernel de 64 (comun en Android) tambien es ARMv7
IS_ARM32 = MACHINE.startswith(("arm", "aarch64")) and struct.calcsize("P") == 4

c_sources = [
    "src/c/arena.c",
    "src/c/tensor.c",
    "src/c/ops_scalar.c",
    "src/c/ops_fast.c",
    "src/c/kernels_asm.c",
    "src/c/matmul.c",
    "src/c/autograd.c",
    "src/c/hilos.c",
    "src/c/transformer.c",
]

macros = []
extra_link_args = []
if os.environ.get("SAMYTENSOR_NO_ASM") == "1":
    macros.append(("ST_NO_ASM", "1"))

if sys.platform == "win32":
    extra_compile_args = ["/O2", "/std:c11"]
    macros.append(("SAMYTENSOR_BUILD_DLL", "1"))
else:
    extra_compile_args = ["-std=c11", "-O3", "-fPIC", "-Wall", "-Wextra"]
    macros.append(("_POSIX_C_SOURCE", "200809L"))
    extra_link_args.append("-lm")
    extra_compile_args.append("-pthread")
    extra_link_args.append("-pthread")
    if IS_ARM32 and os.environ.get("SAMYTENSOR_NO_NEON") != "1":
        extra_compile_args.append("-mfpu=neon")

ext_modules = [
    Extension(
        name="samytensor._libsamytensor",
        sources=c_sources,
        include_dirs=["include", "src/c"],
        define_macros=macros,
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    )
]

setup(
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    ext_modules=ext_modules,
    include_package_data=True,
)
