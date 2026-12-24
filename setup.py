import os
import platform
import sys
from setuptools import Extension, setup

machine = platform.machine().lower()
is_arm32 = machine.startswith("armv7") or machine.startswith("arm")

c_sources = [
    "src/c/arena.c",
    "src/c/tensor.c",
    "src/c/ops_scalar.c",
    "src/c/ops_neon.c",
    "src/c/autograd.c",
]

extra_compile_args = ["-std=c11", "-O3", "-fPIC"]
extra_link_args = []

if sys.platform.startswith("linux") or "android" in sys.platform:
    extra_link_args.append("-lm")

if is_arm32 and os.environ.get("SAMYTENSOR_NO_NEON") != "1":
    extra_compile_args.extend(["-mfpu=neon-vfpv4", "-mfloat-abi=softfp"])

ext_modules = [
    Extension(
        name="samytensor._libsamytensor",
        sources=c_sources,
        include_dirs=["include"],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    )
]

setup(ext_modules=ext_modules)
