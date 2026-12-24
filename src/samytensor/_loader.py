import ctypes
from pathlib import Path


def load_samytensor_library() -> ctypes.CDLL:
    pkg_dir = Path(__file__).resolve().parent

    candidates: list[Path] = []
    for pattern in ("_libsamytensor*.so", "_libsamytensor*.pyd", "_libsamytensor*.dylib"):
        candidates.extend(sorted(pkg_dir.glob(pattern)))

    fallback = pkg_dir / "libsamytensor.so"
    if fallback.exists():
        candidates.append(fallback)

    errors: list[str] = []
    for candidate in candidates:
        try:
            return ctypes.CDLL(str(candidate))
        except OSError as exc:
            errors.append(f"{candidate.name}: {exc}")

    raise FileNotFoundError(
        f"No se pudo cargar la librería nativa en {pkg_dir}. "
        f"Ejecuta 'make lib' o compila la extensión con 'python3 setup.py build_ext --inplace'. "
        f"Detalles: {'; '.join(errors) if errors else 'sin binarios'}"
    )
