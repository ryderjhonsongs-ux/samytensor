"""Bindings ligeros (ctypes, sin numpy) sobre libsamytensor.so."""
from __future__ import annotations

import ctypes
from array import array
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Sequence, Union


class _STMark(ctypes.Structure):
    _fields_ = [("arena_used", ctypes.c_size_t), ("tape_len", ctypes.c_size_t)]


class _STTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_float)),
        ("grad", ctypes.POINTER(ctypes.c_float)),
        ("ndim", ctypes.c_int),
        ("rows", ctypes.c_int),
        ("cols", ctypes.c_int),
        ("size", ctypes.c_size_t),
        ("requires_grad", ctypes.c_int),
    ]


def _load_library() -> ctypes.CDLL:
    pkg_dir = Path(__file__).resolve().parent
    candidates = []
    for pattern in ("_libsamytensor*.so", "_libsamytensor*.pyd", "_libsamytensor*.dylib"):
        candidates.extend(sorted(pkg_dir.glob(pattern)))
    fallback = pkg_dir / "libsamytensor.so"
    if fallback.exists():
        candidates.append(fallback)
    errors = []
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

_LIB = _load_library()
_TensorPtr = ctypes.POINTER(_STTensor)

def _bind_sigs(lib: ctypes.CDLL) -> None:
    void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_float = ctypes.c_float
    c_size_t = ctypes.c_size_t

    sigs = {
        "st_backend_name": ([], ctypes.c_char_p),
        "st_has_neon": ([], c_int),
        "st_has_fma": ([], c_int),
        "st_ctx_create": ([c_size_t, c_size_t], void_p),
        "st_ctx_free": ([void_p], None),
        "st_ctx_seed": ([void_p, ctypes.c_uint32], None),
        "st_ctx_arena_used": ([void_p], c_size_t),
        "st_ctx_arena_cap": ([void_p], c_size_t),
        "st_ctx_mark": ([void_p], _STMark),
        "st_ctx_rewind": ([void_p, _STMark], None),
        "st_tensor_zeros": ([void_p, c_int, c_int, c_int], _TensorPtr),
        "st_tensor_from_data": ([void_p, ctypes.POINTER(c_float), c_int, c_int, c_int], _TensorPtr),
        "st_tensor_randn": ([void_p, c_int, c_int, c_float, c_int], _TensorPtr),
        "st_tensor_zero_grad": ([_TensorPtr], None),
        "st_tensor_copy_data": ([_TensorPtr, ctypes.POINTER(c_float)], None),
        "st_tensor_copy_grad": ([_TensorPtr, ctypes.POINTER(c_float)], None),
        "st_add": ([void_p, _TensorPtr, _TensorPtr], _TensorPtr),
        "st_add_bias": ([void_p, _TensorPtr, _TensorPtr], _TensorPtr),
        "st_mul": ([void_p, _TensorPtr, _TensorPtr], _TensorPtr),
        "st_matmul": ([void_p, _TensorPtr, _TensorPtr], _TensorPtr),
        "st_relu": ([void_p, _TensorPtr], _TensorPtr),
        "st_tanh": ([void_p, _TensorPtr], _TensorPtr),
        "st_sigmoid": ([void_p, _TensorPtr], _TensorPtr),
        "st_softmax": ([void_p, _TensorPtr], _TensorPtr),
        "st_cross_entropy_loss": ([void_p, _TensorPtr, _TensorPtr], _TensorPtr),
        "st_mse_loss": ([void_p, _TensorPtr, _TensorPtr], _TensorPtr),
        "st_tensor_set_data": ([_TensorPtr, ctypes.POINTER(c_float)], None),
        "st_softmax_cross_entropy": ([void_p, _TensorPtr, _TensorPtr], _TensorPtr),
        "st_backward": ([void_p, _TensorPtr], c_int),
        "st_filas": ([void_p, _TensorPtr, _TensorPtr], _TensorPtr),
        "st_norma": ([void_p, _TensorPtr], _TensorPtr),
        "st_escalar_columnas": ([void_p, _TensorPtr, _TensorPtr], _TensorPtr),
        "st_atencion": ([void_p, _TensorPtr, c_int, c_int], _TensorPtr),
        "st_matmul_i8": ([void_p, _TensorPtr, void_p, ctypes.POINTER(c_float), c_int, c_int], _TensorPtr),
        "st_set_hilos": ([c_int], None),
        "st_get_hilos": ([], c_int),
        "st_sgd_step": ([_TensorPtr, c_float], None),
        "st_adamw_create": ([c_size_t, c_float, c_float, c_float, c_float], void_p),
        "st_adamw_step": ([void_p, _TensorPtr, c_float], None),
        "st_adamw_free": ([void_p], None),
    }
    for name, (argtypes, restype) in sigs.items():
        if hasattr(lib, name):
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype

_bind_sigs(_LIB)


def backend_info() -> dict[str, Union[str, bool]]:
    return {
        "backend": _LIB.st_backend_name().decode("utf-8"),
        "neon": bool(_LIB.st_has_neon()),
        "fma": bool(_LIB.st_has_fma()),
    }


def hilos(n: int | None = None) -> int:
    """Cuantos hilos usan las operaciones grandes. Con n, cambia la cantidad.

    Por defecto: los nucleos del equipo (maximo 4), o SAMYTENSOR_HILOS.
    """
    if n is not None:
        _LIB.st_set_hilos(int(n))
    return int(_LIB.st_get_hilos())


def _flatten_2d(data: Sequence) -> tuple[int, int, List[float]]:
    if not data:
        raise ValueError("Los datos del tensor no pueden estar vacios.")
    if isinstance(data[0], (list, tuple)):
        rows, cols = len(data), len(data[0])
        flat: List[float] = []
        for row in data:
            if len(row) != cols:
                raise ValueError("Todas las filas deben tener la misma longitud.")
            flat.extend(float(x) for x in row)
        return rows, cols, flat
    return 1, len(data), [float(x) for x in data]


def _buffer_2d(data) -> tuple[int, int, memoryview] | None:
    """Vista en bytes float32 de un buffer (array, memoryview, NumPy...).

    Devuelve (filas, columnas, bytes), o None si data no es un buffer y debe
    tratarse como lista. Si ya es float32 contiguo no copia los datos.
    """
    if isinstance(data, (list, tuple, bytes, bytearray)):
        return None
    try:
        mv = memoryview(data)
    except TypeError:
        return None
    if mv.ndim not in (1, 2):
        raise ValueError("El buffer debe tener 1 o 2 dimensiones.")
    if 0 in mv.shape:
        raise ValueError("Los datos del tensor no pueden estar vacios.")
    rows, cols = (1, mv.shape[0]) if mv.ndim == 1 else mv.shape
    if mv.format == "f" and mv.c_contiguous:
        return rows, cols, mv.cast("B")
    # Otro tipo (float64, enteros...) o no contiguo: se convierte una vez
    try:
        valores = mv.tolist()
    except NotImplementedError:
        raise ValueError(f"Formato de buffer no soportado: {mv.format!r}") from None
    if mv.ndim == 2:
        valores = [v for fila in valores for v in fila]
    return rows, cols, memoryview(array("f", valores)).cast("B")


class Context:
    def __init__(self, arena_bytes: int = 2 * 1024 * 1024, max_ops: int = 4096) -> None:
        self._ptr = _LIB.st_ctx_create(arena_bytes, max_ops)
        if not self._ptr:
            raise MemoryError("No se pudo crear el contexto (arena) de samytensor.")
        self._gen = 0
        self._epoch_gen = 0

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            _LIB.st_ctx_free(self._ptr)
            self._ptr = None
            self._gen += 1

    def __del__(self) -> None:
        self.close()

    def seed(self, value: int) -> None:
        _LIB.st_ctx_seed(self._ptr, value)

    @property
    def arena_used(self) -> int:
        return int(_LIB.st_ctx_arena_used(self._ptr))

    @property
    def arena_cap(self) -> int:
        return int(_LIB.st_ctx_arena_cap(self._ptr))

    @contextmanager
    def step(self) -> Iterator[None]:
        m = _LIB.st_ctx_mark(self._ptr)
        self._epoch_gen += 1
        active_gen = self._epoch_gen
        try:
            yield
        finally:
            _LIB.st_ctx_rewind(self._ptr, m)
            if self._epoch_gen == active_gen:
                self._epoch_gen += 1

    def _alloc_tensor(self, ptr: ctypes._Pointer, ephemeral: bool) -> Tensor:
        if not ptr:
            raise MemoryError("Arena insuficiente.")
        gen = self._epoch_gen if ephemeral else 0
        return Tensor(self, ptr, gen=gen, ephemeral=ephemeral)

    def zeros(self, rows: int, cols: int, requires_grad: bool = False, ephemeral: bool = False) -> Tensor:
        ptr = _LIB.st_tensor_zeros(self._ptr, rows, cols, int(requires_grad))
        return self._alloc_tensor(ptr, ephemeral=ephemeral)

    def tensor(self, data: Sequence, requires_grad: bool = False, ephemeral: bool = False) -> Tensor:
        buf = _buffer_2d(data)
        if buf is not None:
            return self._tensor_de_bytes(*buf, requires_grad=requires_grad, ephemeral=ephemeral)
        rows, cols, flat = _flatten_2d(data)
        arr = (ctypes.c_float * len(flat))(*flat)
        ptr = _LIB.st_tensor_from_data(self._ptr, arr, rows, cols, int(requires_grad))
        return self._alloc_tensor(ptr, ephemeral=ephemeral)

    def _tensor_de_bytes(
        self, rows: int, cols: int, crudo, requires_grad: bool = False, ephemeral: bool = False
    ) -> Tensor:
        """Crea un tensor desde bytes float32. La arena recibe su propia copia."""
        tipo = ctypes.c_float * (rows * cols)
        # from_buffer evita una copia intermedia, pero exige un buffer escribible
        if memoryview(crudo).readonly:
            arr = tipo.from_buffer_copy(crudo)
        else:
            arr = tipo.from_buffer(crudo)
        ptr = _LIB.st_tensor_from_data(self._ptr, arr, rows, cols, int(requires_grad))
        return self._alloc_tensor(ptr, ephemeral=ephemeral)

    def randn(
        self,
        rows: int,
        cols: int,
        scale: float = 0.5,
        requires_grad: bool = False,
        ephemeral: bool = False,
    ) -> Tensor:
        ptr = _LIB.st_tensor_randn(self._ptr, rows, cols, ctypes.c_float(scale), int(requires_grad))
        return self._alloc_tensor(ptr, ephemeral=ephemeral)


class Tensor:
    def __init__(self, ctx: Context, ptr: ctypes._Pointer, gen: int = 0, ephemeral: bool = False) -> None:
        self.ctx = ctx
        self._ptr = ptr
        self._gen = gen
        self._ephemeral = ephemeral

    def _check_alive(self) -> None:
        if not self.ctx._ptr:
            raise RuntimeError("Contexto cerrado: el Tensor ya no es valido.")
        if self._ephemeral and self._gen != self.ctx._epoch_gen:
            raise RuntimeError("Tensor efimero invalidado tras ctx.step() (use-after-rewind).")

    @property
    def requires_grad(self) -> bool:
        self._check_alive()
        return bool(self._ptr.contents.requires_grad)

    @property
    def shape(self) -> tuple[int, int]:
        self._check_alive()
        st = self._ptr.contents
        return (st.rows, st.cols)

    @property
    def size(self) -> int:
        self._check_alive()
        return int(self._ptr.contents.size)

    def _wrap(self, ptr: ctypes._Pointer, op_name: str) -> Tensor:
        if not ptr:
            raise RuntimeError(f"Fallo en {op_name}: verifica formas o tamano de arena/cinta.")
        return Tensor(self.ctx, ptr, gen=self.ctx._epoch_gen, ephemeral=True)

    def __add__(self, other: Tensor) -> Tensor:
        self._check_alive()
        other._check_alive()
        return self._wrap(_LIB.st_add(self.ctx._ptr, self._ptr, other._ptr), "add")

    def add_bias(self, bias: Tensor) -> Tensor:
        self._check_alive()
        bias._check_alive()
        return self._wrap(_LIB.st_add_bias(self.ctx._ptr, self._ptr, bias._ptr), "add_bias")

    def __mul__(self, other: Tensor) -> Tensor:
        self._check_alive()
        other._check_alive()
        return self._wrap(_LIB.st_mul(self.ctx._ptr, self._ptr, other._ptr), "mul")

    def __matmul__(self, other: Tensor) -> Tensor:
        self._check_alive()
        other._check_alive()
        return self._wrap(_LIB.st_matmul(self.ctx._ptr, self._ptr, other._ptr), "matmul")

    def __truediv__(self, numero: float) -> Tensor:
        self._check_alive()
        filas, cols = self.shape
        escala = self.ctx.tensor([[1 / numero] * cols] * filas, ephemeral=True)
        return self * escala

    def __str__(self) -> str:
        return "\n".join(
            "[" + ", ".join(f"{v:g}" for v in fila) + "]" for fila in self.to_list()
        )

    def relu(self) -> Tensor:
        self._check_alive()
        return self._wrap(_LIB.st_relu(self.ctx._ptr, self._ptr), "relu")

    def tanh(self) -> Tensor:
        self._check_alive()
        return self._wrap(_LIB.st_tanh(self.ctx._ptr, self._ptr), "tanh")

    def sigmoid(self) -> Tensor:
        self._check_alive()
        return self._wrap(_LIB.st_sigmoid(self.ctx._ptr, self._ptr), "sigmoid")

    def softmax(self) -> Tensor:
        self._check_alive()
        return self._wrap(_LIB.st_softmax(self.ctx._ptr, self._ptr), "softmax")

    def cross_entropy(self, target: Tensor) -> Tensor:
        self._check_alive()
        target._check_alive()
        return self._wrap(_LIB.st_cross_entropy_loss(self.ctx._ptr, self._ptr, target._ptr), "cross_entropy")

    def softmax_cross_entropy(self, target: Tensor) -> Tensor:
        """Recibe logits (sin softmax)."""
        self._check_alive()
        target._check_alive()
        return self._wrap(
            _LIB.st_softmax_cross_entropy(self.ctx._ptr, self._ptr, target._ptr),
            "softmax_cross_entropy",
        )

    def set_data(self, data: Sequence) -> None:
        """Copia valores nuevos en el mismo tensor, sin gastar arena."""
        self._check_alive()
        rows, cols, flat = _flatten_2d(data)
        if (rows, cols) != self.shape:
            raise ValueError(f"Forma {(rows, cols)} distinta de {self.shape}.")
        _LIB.st_tensor_set_data(self._ptr, (ctypes.c_float * len(flat))(*flat))

    def filas(self, indices: Sequence[int]) -> Tensor:
        """Elige filas de esta tabla (embedding)."""
        self._check_alive()
        idx = self.ctx.tensor([list(indices)], ephemeral=True)
        return self._wrap(_LIB.st_filas(self.ctx._ptr, self._ptr, idx._ptr), "filas")

    def norma(self) -> Tensor:
        """Normaliza cada fila: media 0 y varianza 1."""
        self._check_alive()
        return self._wrap(_LIB.st_norma(self.ctx._ptr, self._ptr), "norma")

    def escalar_columnas(self, pesos: Tensor) -> Tensor:
        self._check_alive()
        pesos._check_alive()
        return self._wrap(_LIB.st_escalar_columnas(self.ctx._ptr, self._ptr, pesos._ptr), "escalar_columnas")

    def atencion(self, cabezas: int, bloque: int) -> Tensor:
        """Atencion causal. self tiene columnas q, k, v; cada `bloque` filas son una secuencia."""
        self._check_alive()
        return self._wrap(_LIB.st_atencion(self.ctx._ptr, self._ptr, cabezas, bloque), "atencion")

    def mse(self, target: Tensor) -> Tensor:
        self._check_alive()
        target._check_alive()
        return self._wrap(_LIB.st_mse_loss(self.ctx._ptr, self._ptr, target._ptr), "mse")

    def backward(self) -> None:
        self._check_alive()
        if _LIB.st_backward(self.ctx._ptr, self._ptr) != 0:
            raise RuntimeError("backward() requiere un escalar [1, 1] con requires_grad=True.")

    def zero_grad(self) -> None:
        self._check_alive()
        _LIB.st_tensor_zero_grad(self._ptr)

    def sgd(self, lr: float) -> None:
        self._check_alive()
        _LIB.st_sgd_step(self._ptr, float(lr))

    def item(self) -> float:
        self._check_alive()
        return float(self._ptr.contents.data[0])

    def to_list(self) -> List[List[float]]:
        self._check_alive()
        rows, cols = self.shape
        buf = (ctypes.c_float * (rows * cols))()
        _LIB.st_tensor_copy_data(self._ptr, buf)
        flat = list(buf)
        return [flat[i * cols : (i + 1) * cols] for i in range(rows)]

    def grad(self) -> List[List[float]]:
        self._check_alive()
        if not self._ptr.contents.grad:
            raise ValueError("Este tensor no tiene gradiente asignado (requires_grad=False).")
        rows, cols = self.shape
        buf = (ctypes.c_float * (rows * cols))()
        _LIB.st_tensor_copy_grad(self._ptr, buf)
        flat = list(buf)
        return [flat[i * cols : (i + 1) * cols] for i in range(rows)]


class AdamW:
    def __init__(
        self,
        params: Sequence[Tensor],
        lr: float = 1e-2,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.params = list(params)
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self._states = [
            _LIB.st_adamw_create(
                        ctypes.c_size_t(t.size),
                        ctypes.c_float(self.beta1),
                        ctypes.c_float(self.beta2),
                        ctypes.c_float(self.eps),
                        ctypes.c_float(self.weight_decay),
                    )
            for t in self.params
        ]
        if any(not s for s in self._states):
            self.close()
            raise MemoryError("No se pudo crear el estado de AdamW.")

    def close(self) -> None:
        for idx, st in enumerate(getattr(self, "_states", ())):
            if st:
                _LIB.st_adamw_free(st)
                self._states[idx] = None

    def __del__(self) -> None:
        self.close()

    def zero_grad(self) -> None:
        for t in self.params:
            t.zero_grad()

    def step(self) -> None:
        for t, st in zip(self.params, self._states):
            t._check_alive()
            _LIB.st_adamw_step(st, t._ptr, self.lr)
