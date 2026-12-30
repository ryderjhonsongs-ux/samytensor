"""Hilos, piezas de transformer, MiniGPT e int8."""
import os
import tempfile

from samytensor import Context, hilos
from samytensor.transformers import MiniGPT


def falla(tipo, funcion):
    try:
        funcion()
    except tipo:
        return True
    return False


# Con 1 o varios hilos, el mismo resultado
ctx = Context(arena_bytes=1 << 23)
ctx.seed(3)
a, b = ctx.randn(203, 97), ctx.randn(97, 111)
salidas = []
for n in (1, 2, 4):
    hilos(n)
    with ctx.step():
        salidas.append((a @ b).to_list())
assert salidas[0] == salidas[1] == salidas[2]
print("[OK] matmul igual con 1, 2 y 4 hilos")

with ctx.step():
    t = ctx.randn(4, 6)
    assert falla(RuntimeError, lambda: t.filas([4]))
    assert falla(RuntimeError, lambda: t.filas([-1]))
    assert falla(RuntimeError, lambda: t.atencion(1, 3))   # 4 filas no se dividen en bloques de 3
    assert falla(RuntimeError, lambda: t.atencion(3, 4))   # 2 columnas no se dividen en 3 cabezas
print("[OK] formas invalidas dan error")

# La atencion es causal: cambiar la ultima letra no afecta a las anteriores
gpt = MiniGPT("abcd", bloque=8, dim=16, cabezas=2, capas=2)
with gpt.ctx.step():
    x = gpt._logits([0, 1, 2, 3, 0, 1, 2, 3], 8).to_list()
with gpt.ctx.step():
    y = gpt._logits([0, 1, 2, 3, 0, 1, 2, 0], 8).to_list()
assert x[:7] == y[:7] and x[7] != y[7]
print("[OK] atencion causal")

texto = "la tortuga lee y la rana nada. " * 20
gpt = MiniGPT.desde_texto(texto, bloque=24, dim=32, cabezas=4, capas=2)
primera = gpt.entrenar(texto, pasos=1, lote=8)
ultima = gpt.entrenar(texto, pasos=250, lote=8, taza=0.005)
assert ultima < 0.3 < primera, (primera, ultima)
escrito = gpt.generar("la tortuga ", 40, temperatura=0)
assert escrito.startswith("la tortuga lee y la rana nada."), repr(escrito)
print(f"[OK] aprende: perdida {primera:.2f} -> {ultima:.3f}, escribe {escrito!r}")

with tempfile.TemporaryDirectory() as d:
    ruta = os.path.join(d, "gpt.json")
    gpt.guardar(ruta)
    assert MiniGPT.abrir(ruta).generar("la ", 30, temperatura=0) == gpt.generar("la ", 30, temperatura=0)
print("[OK] guardar y abrir")


def logits():
    with gpt.ctx.step():
        return gpt._logits(gpt.codificar("la tortuga lee y la rana"), 24).to_list()


real = logits()
tamano = gpt.cuantizar()
aprox = logits()
rango = max(map(max, real)) - min(map(min, real))
error = max(abs(p - q) for f, g in zip(real, aprox) for p, q in zip(f, g)) / rango
assert error < 0.05, error
assert gpt.generar("la tortuga ", 40, temperatura=0) == escrito
gpt.entrenar(texto, pasos=1, lote=8)
assert gpt._int8 is None
print(f"[OK] int8: error maximo {error:.2%}, matrices en {tamano} bytes")

ctx_usado = gpt.ctx.arena_used
for _ in range(200):
    gpt.generar("la ", 1)
assert gpt.ctx.arena_used == ctx_usado
assert falla(ValueError, lambda: gpt.generar("xyz", 1))
assert falla(ValueError, lambda: gpt.generar("", 1))
assert falla(ValueError, lambda: gpt.entrenar("la", pasos=1))
print("[OK] sin fuga de memoria y errores claros")
