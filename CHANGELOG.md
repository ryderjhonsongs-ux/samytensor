# Cambios

## 0.4.1

- Tensor / numero
- print(tensor) muestra una fila por linea

## 0.4.0

### Nuevo
- `matmul` y la atención reparten el trabajo entre hilos. `hilos(n)` o `SAMYTENSOR_HILOS` cambian la cantidad (por defecto, hasta 4).
- Operaciones para transformers, con gradiente: `filas` (embedding), `norma`, `escalar_columnas` y `atencion` (causal, varias cabezas).
- `samytensor.transformers.MiniGPT`: entrena con un texto y escribe.
- int8 para generar: `MiniGPT.cuantizar()`.
- `tests/test_transformer.py` y `bench/medir_gpt.py`.

### A tener en cuenta
- La 0.4.0 se probó en x86_64 y en ARMv7 emulado. Falta medirla en un teléfono.
- En x86_64, int8 genera más lento que float32.
- Windows sigue en un solo hilo.

## 0.3.0

### Nuevo
- `Red.entrenar`, `Red.predecir` y `Context.tensor` aceptan buffers (`memoryview`, `array`, arreglos NumPy). Con datos `float32` contiguos no se crean listas intermedias: menos memoria y menos tiempo. NumPy sigue sin ser una dependencia.
- `bench/medir.py`: mide arranque, entrenamiento, predicción y RAM pico, con listas y con buffers.
- `tests/test_buffers.py`, incluido en `make test`.

### Sin cambios
- El código en C y ensamblador es el mismo que en 0.2.0.
- Las listas funcionan igual que antes y `predecir` sigue devolviendo listas.

### Documentación
- Instalación con `pip install samytensor`.
- Registradas las pruebas en un teléfono Android ARMv7.
- Medido en ese teléfono con buffers frente a listas: entrenar 6.6 veces más rápido, predecir 15 veces, y la mitad de RAM pico.

## 0.2.0

- Kernels en ensamblador para x86_64, x86, ARM64 y ARMv7, con alternativa en C.
- Aprendizaje por refuerzo: `samytensor.rl` con DQN y REINFORCE.
