import os
import platform
import sys
from pathlib import Path
from setuptools import Extension, find_packages, setup

ROOT = Path(__file__).resolve().parent
MACHINE = platform.machine().lower()
IS_ARM32 = MACHINE.startswith("armv7") or (MACHINE.startswith("arm") and "64" not in MACHINE)
IS_ARM64 = "aarch64" in MACHINE or "arm64" in MACHINE

no_neon = (
    os.environ.get("SAMYTENSOR_NO_NEON") == "1"
    or os.environ.get("SAMYTENSOR_DISABLE_NEON") == "1"
)

c_sources = [
    "src/c/arena.c",
    "src/c/tensor.c",
    "src/c/ops_scalar.c",
    "src/c/autograd.c",
]

extra_compile_args = []
extra_link_args = []
macros = []

if (IS_ARM32 or IS_ARM64) and not no_neon:
    c_sources.append("src/c/ops_neon.c")
else:
    macros.append(("ST_FORCE_SCALAR_FALLBACK", "1"))

if sys.platform == "win32":
    extra_compile_args = ["/O2", "/std:c11"]
    macros.append(("SAMYTENSOR_BUILD_DLL", "1"))
else:
    extra_compile_args = ["-std=c11", "-O3", "-fPIC", "-Wall", "-Wextra"]
    if sys.platform.startswith("linux") or "android" in sys.platform:
        macros.append(("_POSIX_C_SOURCE", "200809L"))
        extra_link_args.append("-lm")
    if IS_ARM32 and not no_neon:
        extra_compile_args.extend(["-mfpu=neon-vfpv4", "-mfloat-abi=softfp"])

ext_modules = [
    Extension(
        name="samytensor._libsamytensor",
        sources=[s for s in c_sources if (ROOT / s).exists()],
        include_dirs=[str(ROOT / "include")],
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
