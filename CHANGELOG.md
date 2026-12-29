# Cambios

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
