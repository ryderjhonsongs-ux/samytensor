# samytensor

Motor de tensores en **C11 + ensamblador** con API en Python. Sirve para entrenar redes neuronales pequeñas y agentes de aprendizaje por refuerzo en **Termux** y **Linux**, sin NumPy ni otras dependencias.

- Autograd, optimizadores SGD y AdamW
- `Red`: redes densas en pocas líneas
- `samytensor.rl`: DQN y REINFORCE
- Memoria por arena, con marcas que se reciclan en cada paso

## Contenido

- [Instalación](#instalación)
- [Inicio rápido](#inicio-rápido)
- [Red](#red)
- [Aprendizaje por refuerzo](#aprendizaje-por-refuerzo)
- [API de bajo nivel](#api-de-bajo-nivel)
- [Plataformas](#plataformas)
- [Desarrollo](#desarrollo)
- [Problemas comunes](#problemas-comunes)
- [Limitaciones](#limitaciones)

## Instalación

Necesitas Python 3.9 o superior y un compilador de C.

En Termux:

```bash
pkg install python clang
pip install samytensor-0.2.0.tar.gz
```

Desde el código fuente:

```bash
git clone https://github.com/ryderjhonsongs-ux/samytensor.git
cd samytensor
pip install .
```

## Inicio rápido

La función XOR con una red de una capa oculta:

```python
from samytensor import Red

x = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [[0], [1], [1], [0]]

red = Red([2, 8, 1])
perdida = red.entrenar(x, y, vueltas=2000, taza=0.05)

print(perdida)
print(red.predecir(x))
```

## Red

```python
Red(capas, activaciones=None, peso_l2=0.0, semilla=1)
```

| Parámetro | Qué es |
|---|---|
| `capas` | Neuronas por capa, ej. `[2, 8, 1]` |
| `activaciones` | Una por cada par de capas: `"tanh"`, `"relu"`, `"sigmoid"` (o `"sig"`), `"softmax"`, `"lineal"`. Por defecto: `tanh` y al final `sigmoid` |
| `peso_l2` | Decaimiento de pesos (solo AdamW) |
| `semilla` | Fija los pesos iniciales |

### Entrenar

```python
red.entrenar(x, y, vueltas=1000, taza=0.01,
             optimizador="adamw", perdida="mse", lote=None)
```

- `optimizador`: `"adamw"` o `"sgd"`.
- `perdida`: `"mse"`, o `"cruzada"` para clasificar (la última capa debe ser `softmax`).
- `lote`: tamaño de mini-lote. Con `None` usa todos los datos a la vez.
- Devuelve la pérdida del último lote.

Clasificación:

```python
from samytensor import Red

x = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [[1, 0], [0, 1], [0, 1], [1, 0]]   # una columna por clase

red = Red([2, 8, 2], ["tanh", "softmax"])
red.entrenar(x, y, vueltas=300, taza=0.05, perdida="cruzada")
print(red.predecir(x))                  # probabilidades
```

### Guardar y cargar

```python
red.guardar("modelo.json")        # arquitectura y pesos
otra = Red.abrir("modelo.json")   # crea la red completa
red.cargar("modelo.json")         # solo pesos, en una red igual
```

No se guarda el estado del optimizador.

## Aprendizaje por refuerzo

Un **agente** prueba acciones en un **entorno**, recibe premios y aprende cuáles le convienen.

```python
from samytensor.rl import DQN, Rejilla

juego = Rejilla(4)   # ir de una esquina a la opuesta
agente = DQN(juego.n_estados, juego.n_acciones)

premios = agente.entrenar(juego, episodios=120, max_pasos=60)
print(premios[-5:])
```

`entrenar` devuelve el premio total de cada episodio. En `Rejilla`, cada paso cuesta 0.01 y llegar a la meta da 1.

### Algoritmos

| Clase | Idea | Parámetros (valor por defecto) |
|---|---|---|
| `DQN` | Estima cuánto vale cada acción y repasa jugadas guardadas | `oculta=32, gamma=0.95, taza=0.01, memoria=5000, lote=32, semilla=1` |
| `Reinforce` | Ajusta directamente la probabilidad de cada acción | `oculta=32, gamma=0.99, taza=0.01, semilla=1` |

- `gamma` indica cuánto importan los premios futuros.
- `agente.accion(estado, explorar=False)` usa lo aprendido, sin azar.
- `Reinforce` es más inestable: en una prueba llegó a la meta con 3 de 5 semillas y `DQN` con 5 de 5.

### Tu propio entorno

Hereda de `Entorno` y define:

| Elemento | Qué devuelve o contiene |
|---|---|
| `n_estados` | Cuántos números describen la situación |
| `n_acciones` | Cuántas jugadas posibles hay |
| `reiniciar()` | El estado inicial (lista de números) |
| `paso(accion)` | `(estado, premio, terminado)`; `accion` va de 0 a `n_acciones - 1` |

`terminado` significa que el juego acabó de verdad. El límite de pasos ya lo controla `max_pasos`.

## API de bajo nivel

```python
from samytensor import AdamW, Context

ctx = Context(arena_bytes=1 << 20)
ctx.seed(1)

x = ctx.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
y = ctx.tensor([[0], [1], [1], [0]])
w1 = ctx.randn(2, 8, requires_grad=True)
b1 = ctx.zeros(1, 8, requires_grad=True)
w2 = ctx.randn(8, 1, requires_grad=True)
b2 = ctx.zeros(1, 1, requires_grad=True)

opt = AdamW([w1, b1, w2, b2], lr=0.05)

for _ in range(1000):
    with ctx.step():          # libera los temporales al salir
        opt.zero_grad()
        h = (x @ w1).add_bias(b1).tanh()
        perdida = (h @ w2).add_bias(b2).mse(y)
        perdida.backward()
        opt.step()
        valor = perdida.item()

print(valor)
```

Crea los datos y pesos **fuera** de `ctx.step()`. Los resultados de operaciones dentro del paso dejan de ser válidos al salir: cópialos antes con `item()` o `to_list()`.

| Grupo | Disponible |
|---|---|
| Crear | `ctx.tensor`, `ctx.zeros`, `ctx.randn` |
| Operaciones | `+`, `*`, `@`, `add_bias`, `relu`, `tanh`, `sigmoid`, `softmax` |
| Pérdidas | `mse`, `cross_entropy` (recibe probabilidades), `softmax_cross_entropy` (recibe logits) |
| Gradientes | `backward`, `grad`, `zero_grad`, `sgd` |
| Leer y escribir | `item`, `to_list`, `set_data`, `shape`, `size` |
| Otros | `AdamW`, `save_weights`, `load_weights`, `backend_info` |

Los tensores son de 2 dimensiones y `float32`.

## Plataformas

| Arquitectura | Kernel de `matmul` |
|---|---|
| x86_64 | AVX2+FMA si la CPU lo tiene; si no, SSE2 |
| x86 (32 bits) | SSE2 |
| ARM64 | NEON |
| ARMv7 | NEON |
| Otras | C portable |

Para ver cuál se está usando:

```python
from samytensor import backend_info
print(backend_info())
```

Opciones de compilación (variables de entorno):

- `SAMYTENSOR_NO_ASM=1`: usa el kernel en C.
- `SAMYTENSOR_NO_NEON=1`: en ARMv7, no añade `-mfpu=neon`.

## Desarrollo

```bash
make lib      # compila la librería
make test     # pruebas en C y Python
make bench    # mide matmul
```

`make` usa `clang`; para GCC: `make test CC=gcc`.

```text
include/samytensor.h      API en C
src/c/kernels_asm.c       kernels en ensamblador
src/c/matmul.c            matmul por bloques
src/c/ops_fast.c          operaciones vectorizadas
src/c/autograd.c          cinta, gradientes y optimizadores
src/samytensor/core.py    Context, Tensor, AdamW
src/samytensor/modelo.py  Red
src/samytensor/rl.py      aprendizaje por refuerzo
tests/  bench/            pruebas y mediciones
```

## Problemas comunes

| Mensaje | Qué hacer |
|---|---|
| `No se pudo cargar la librería nativa` | Reinstala con `pip install .` y revisa que la compilación no falle |
| `Arena insuficiente` | Usa `Context(arena_bytes=...)` con más memoria |
| `Fallo en <operación>` | Revisa las formas; también puede faltar arena o cinta (`max_ops`) |
| `Tensor efimero invalidado` | Estás usando un resultado fuera de su `ctx.step()` |

## Limitaciones

- Solo CPU y capas densas: no hay GPU, convoluciones, dropout ni normalización.
- Pensado para redes pequeñas y medianas.
- Android: los kernels compilan, pero falta probarlos en un teléfono.
- ARM y x86 de 32 bits se probaron emulados, solo con las pruebas en C.

## Licencia

MIT. Ver [LICENSE](LICENSE).
