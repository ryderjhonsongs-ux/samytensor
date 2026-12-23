# samytensor

Motor de tensores ligero en **C11** con bindings en **Python (`ctypes`, sin NumPy)**, diseñado para entrenar redes pequeñas/medianas en **Termux** sobre **ARMv7 NEON + VFPv4 (FMA)** usando un kernel `matmul` tipo BLIS (4x8) y memoria gestionada por **arena lineal**.

---

## Características principales

* **Sin NumPy:** tensores y operaciones expuestos directo vía `ctypes` contra `libsamytensor.so`.
* **Aceleración ARMv7 NEON + VFPv4:** `matmul` por paneles (`BLIS-4x8`), con fallback escalar y limpieza automática de buffers de empaquetado mediante destructor.
* **Arena con marcas (`mark` / `rewind`):** recicla la memoria temporal de cada paso sin fugas, con guarda anti-*use-after-rewind* en Python.
* **Autograd en cinta:** `add`, `add_bias`, `mul`, `matmul`, `relu`, `tanh`, `sigmoid`, `softmax`, `mse_loss` y `cross_entropy`.
* **Optimizadores:** `SGD` y `AdamW` (momento, varianza, corrección de sesgo y `weight_decay`).
* **Persistencia simple:** `save_weights` y `load_weights` en JSON respetando `shape` y `requires_grad`.

---

## Estructura del proyecto

```text
samytensor/
├── include/samytensor.h          # Contrato C (arena, tensores, ops, autograd, AdamW)
├── src/c/
│   ├── arena.c                   # Arena alineada a 16 bytes
│   ├── tensor.c                  # Creación, copia y gradientes
│   ├── ops_scalar.c              # Referencia escalar y gradiente base
│   ├── ops_neon.c                # Kernels NEON/FMA + destructor de buffers
│   └── autograd.c                # Cinta, backward, SGD y AdamW
├── src/samytensor/
│   ├── __init__.py               # Exportaciones públicas
│   ├── core.py                   # Context, Tensor, AdamW y guarda de ciclo de vida
│   └── io.py                     # save_weights / load_weights
├── tests/
│   ├── test_ops.c                # Paridad matmul + grad_check (ReLU, tanh, softmax+CE)
│   └── test_basico.py            # Prueba de humo y XOR con arena constante
├── examples/xor.c                # Ejemplo XOR en C
├── bench/bench_matmul.c          # Benchmark escalar vs NEON
└── Makefile


