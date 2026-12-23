"""Bindings ligeros (ctypes, sin numpy) sobre libsamytensor.so."""
from __future__ import annotations

import ctypes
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
    lib_path = Path(__file__).resolve().parent / "libsamytensor.so"
    if not lib_path.exists():
        raise FileNotFoundError(
            f"No se encontro {lib_path}. Ejecuta 'make lib' en la raiz de samytensor."
        )
    lib = ctypes.CDLL(str(lib_path))
    c_ctx_p = ctypes.c_void_p
    c_ten_p = ctypes.POINTER(_STTensor)
    c_flt_p = ctypes.POINTER(ctypes.c_float)

    lib.st_backend_name.restype = ctypes.c_char_p
    lib.st_has_neon.restype = ctypes.c_int
    lib.st_has_fma.restype = ctypes.c_int

    lib.st_ctx_create.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    lib.st_ctx_create.restype = c_ctx_p
    lib.st_ctx_free.argtypes = [c_ctx_p]
    lib.st_ctx_mark.argtypes = [c_ctx_p]
    lib.st_ctx_mark.restype = _STMark
    lib.st_ctx_rewind.argtypes = [c_ctx_p, _STMark]
    lib.st_ctx_seed.argtypes = [c_ctx_p, ctypes.c_uint32]
    lib.st_ctx_arena_used.argtypes = [c_ctx_p]
    lib.st_ctx_arena_used.restype = ctypes.c_size_t
    lib.st_ctx_arena_cap.argtypes = [c_ctx_p]
    lib.st_ctx_arena_cap.restype = ctypes.c_size_t
    lib.st_ctx_tape_len.argtypes = [c_ctx_p]
    lib.st_ctx_tape_len.restype = ctypes.c_size_t

    lib.st_tensor_zeros.argtypes = [c_ctx_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.st_tensor_zeros.restype = c_ten_p
    lib.st_tensor_from_data.argtypes = [c_ctx_p, c_flt_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.st_tensor_from_data.restype = c_ten_p
    lib.st_tensor_randn.argtypes = [c_ctx_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int]
    lib.st_tensor_randn.restype = c_ten_p

    lib.st_tensor_zero_grad.argtypes = [c_ten_p]
    lib.st_tensor_copy_data.argtypes = [c_ten_p, c_flt_p]
    lib.st_tensor_copy_grad.argtypes = [c_ten_p, c_flt_p]

    for name in ("st_add", "st_add_bias", "st_mul", "st_matmul", "st_mse_loss"):
        fn = getattr(lib, name)
        fn.argtypes = [c_ctx_p, c_ten_p, c_ten_p]
        fn.restype = c_ten_p
    lib.st_relu.argtypes = [c_ctx_p, c_ten_p]
    lib.st_relu.restype = c_ten_p
    lib.st_tanh.argtypes = [c_ctx_p, c_ten_p]
    lib.st_tanh.restype = c_ten_p
    for name in ("st_sigmoid", "st_softmax"):
        fn = getattr(lib, name)
        fn.argtypes = [c_ctx_p, c_ten_p]
        fn.restype = c_ten_p
    lib.st_cross_entropy_loss.argtypes = [c_ctx_p, c_ten_p, c_ten_p]
    lib.st_cross_entropy_loss.restype = c_ten_p
    lib.st_backward.argtypes = [c_ctx_p, c_ten_p]
    lib.st_backward.restype = ctypes.c_int
    lib.st_sgd_step.argtypes = [c_ten_p, ctypes.c_float]
    lib.st_adamw_create.argtypes = [ctypes.c_size_t, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float]
    lib.st_adamw_create.restype = ctypes.c_void_p
    lib.st_adamw_free.argtypes = [ctypes.c_void_p]
    lib.st_adamw_step.argtypes = [ctypes.c_void_p, c_ten_p, ctypes.c_float]
    return lib


_LIB = _load_library()


def backend_info() -> dict[str, Union[str, bool]]:
    return {
        "backend": _LIB.st_backend_name().decode("utf-8"),
        "neon": bool(_LIB.st_has_neon()),
        "fma": bool(_LIB.st_has_fma()),
    }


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
        rows, cols, flat = _flatten_2d(data)
        arr = (ctypes.c_float * len(flat))(*flat)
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
        ptr = _LIB.st_tensor_randn(self._ptr, rows, cols, float(scale), int(requires_grad))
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
            _LIB.st_adamw_create(t.size, self.beta1, self.beta2, self.eps, self.weight_decay)
            for t in self.params
        ]
        if any(not s for s in self._states):
            self.close()
            raise MemoryError("No se pudo crear el estado de AdamW.")

    def close(self) -> None:
        for idx, st in enumerate(self._states):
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
            t.sgd(0.0) if False else None
            _LIB.st_adamw_step(st, t._ptr, self.lr)
