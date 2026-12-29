"""Los buffers deben dar exactamente los mismos resultados que las listas."""
from array import array

from samytensor import Context, Red


def matriz(filas):
    """Lista de listas -> memoryview float32 de 2 dimensiones (sin NumPy)."""
    plano = array("f", (v for f in filas for v in f))
    return memoryview(plano).cast("B").cast("f", [len(filas), len(filas[0])])


def falla(funcion):
    try:
        funcion()
    except ValueError:
        return True
    return False


X = [[(i * 7 + j) % 11 / 11 for j in range(5)] for i in range(23)]
Y = [[1.0, 0.0] if sum(f) < 2.3 else [0.0, 1.0] for f in X]

for lote in (None, 1, 4, 23, 100):
    for perdida, acts in (("cruzada", ["tanh", "softmax"]), ("mse", ["relu", "sigmoid"])):
        for opt in ("adamw", "sgd"):
            a, b = Red([5, 8, 2], acts), Red([5, 8, 2], acts)
            kw = dict(vueltas=5, lote=lote, perdida=perdida, optimizador=opt)
            assert a.entrenar(X, Y, **kw) == b.entrenar(matriz(X), matriz(Y), **kw)
            assert a.predecir(X) == b.predecir(matriz(X)) == a.predecir(matriz(X))
print("[OK] listas y buffers dan resultados identicos")

# Mezcla, solo lectura y float64
base = Red([5, 8, 2])
esperado = base.entrenar(X, Y, vueltas=3, lote=4)
solo_lectura = memoryview(bytes(matriz(X))).cast("f", [23, 5])
assert solo_lectura.readonly
dobles = array("d", (v for f in X for v in f))
dobles = memoryview(dobles).cast("B").cast("d", [23, 5])
for x in (matriz(X), solo_lectura, dobles):
    assert Red([5, 8, 2]).entrenar(x, Y, vueltas=3, lote=4) == esperado
print("[OK] mezcla lista/buffer, solo lectura y float64")

# El buffer original no se modifica
m = matriz(X)
antes = m.tobytes()
Red([5, 8, 2]).entrenar(m, matriz(Y), vueltas=3, lote=4)
assert m.tobytes() == antes
print("[OK] los datos de entrada no cambian")

ctx = Context()
assert ctx.tensor(matriz([[1, 2], [3, 4]])).to_list() == [[1.0, 2.0], [3.0, 4.0]]
assert ctx.tensor(array("f", [1, 2, 3])).to_list() == [[1.0, 2.0, 3.0]]
plano = array("f", [0.0] * 5)
assert falla(lambda: Red([5, 2]).entrenar(plano, Y[:5]))
assert falla(lambda: Red([5, 2]).entrenar(matriz(X), matriz(Y[:4])))
assert falla(lambda: ctx.tensor(array("f")))
print("[OK] Context.tensor y errores claros")
