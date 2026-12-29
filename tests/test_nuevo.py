from samytensor import Red
from samytensor.rl import DQN, Reinforce, Rejilla

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
Y = [[1, 0], [0, 1], [0, 1], [1, 0]]

red = Red([2, 8, 2], ["tanh", "softmax"])
assert red.entrenar(X, Y, vueltas=300, taza=0.05, perdida="cruzada", lote=3) < 0.1
red.predecir(X)
usado = red.ctx.arena_used
for _ in range(40000):
    red.predecir(X)
assert red.ctx.arena_used == usado
print("[OK] entropia cruzada y sin fuga de memoria")

red.guardar("_modelo.json")
assert Red.abrir("_modelo.json").predecir(X) == red.predecir(X)
import os
os.remove("_modelo.json")
print("[OK] guardar y abrir")

a, b, c = Red([3, 3], semilla=7), Red([3, 3], semilla=7), Red([3, 3], semilla=8)
assert a.predecir([[1, 2, 3]]) == b.predecir([[1, 2, 3]]) != c.predecir([[1, 2, 3]])
try:
    Red([2, 1], ["rleu"])
    raise SystemExit("debio fallar")
except ValueError:
    print("[OK] semilla y activaciones")

for clase, episodios in ((DQN, 120), (Reinforce, 500)):
    juego = Rejilla(4)
    agente = clase(juego.n_estados, juego.n_acciones)
    agente.entrenar(juego, episodios=episodios, max_pasos=60)
    estado, pasos, fin = juego.reiniciar(), 0, False
    while not fin and pasos < 30:
        estado, _, fin = juego.paso(agente.accion(estado, explorar=False))
        pasos += 1
    assert fin, f"{clase.__name__} no llego a la meta"
    print(f"[OK] {clase.__name__} llega a la meta en {pasos} pasos (optimo: 6)")
