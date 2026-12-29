"""Mide samytensor en este equipo: listas contra buffers. Solo usa Python.

    python bench/medir.py                 # prueba normal
    python bench/medir.py --muestras 500  # si el telefono va justo de memoria
"""
import argparse
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from array import array

CLASES = 10


def memoria_pico_mb():
    try:
        with open("/proc/self/status") as f:
            for linea in f:
                if linea.startswith("VmHWM"):
                    return int(linea.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


def hijo(modo, a):
    """Cada modo corre en su propio proceso para que la memoria no se mezcle."""
    t = time.perf_counter()
    from samytensor import Red

    red = Red([a.entradas, a.ocultas, CLASES], ["relu", "softmax"])
    arranque = time.perf_counter() - t

    azar = random.Random(1)
    px = array("f", (azar.random() for _ in range(a.muestras * a.entradas)))
    py = array("f", bytes(4 * a.muestras * CLASES))
    for i in range(a.muestras):
        py[i * CLASES + azar.randrange(CLASES)] = 1.0
    x = memoryview(px).cast("B").cast("f", [a.muestras, a.entradas])
    y = memoryview(py).cast("B").cast("f", [a.muestras, CLASES])
    if modo == "listas":
        x, y = x.tolist(), y.tolist()
        del px, py

    def medir(funcion):
        tiempos = []
        for _ in range(a.repeticiones):
            t = time.perf_counter()
            funcion()
            tiempos.append(time.perf_counter() - t)
        return statistics.median(tiempos)

    entrenar = medir(lambda: red.entrenar(x, y, vueltas=1, lote=a.lote,
                                          taza=0.001, perdida="cruzada"))
    predecir = medir(lambda: red.predecir(x))
    print(arranque, entrenar, predecir, memoria_pico_mb())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--muestras", type=int, default=2000)
    p.add_argument("--entradas", type=int, default=784)
    p.add_argument("--ocultas", type=int, default=256)
    p.add_argument("--lote", type=int, default=128)
    p.add_argument("--repeticiones", type=int, default=3)
    p.add_argument("--modo", choices=["listas", "buffers"])
    a = p.parse_args()
    if a.modo:
        return hijo(a.modo, a)

    from samytensor import backend_info

    print(f"Equipo: {platform.machine()}, Python {platform.python_version()}, "
          f"{os.cpu_count()} nucleos")
    print(f"Backend: {backend_info()['backend']}")
    print(f"Red [{a.entradas}, {a.ocultas}, {CLASES}], {a.muestras} muestras, "
          f"lote {a.lote}, mediana de {a.repeticiones}\n")
    print(f"{'modo':8} {'arranque':>9} {'1 vuelta':>9} {'predecir':>9} {'RAM pico':>9}")
    for modo in ("listas", "buffers"):
        orden = [sys.executable, os.path.abspath(__file__), "--modo", modo]
        for nombre in ("muestras", "entradas", "ocultas", "lote", "repeticiones"):
            orden += [f"--{nombre}", str(getattr(a, nombre))]
        r = subprocess.run(orden, capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"Fallo el modo {modo}:\n{r.stderr}")
        arr, ent, pred, ram = map(float, r.stdout.split())
        print(f"{modo:8} {arr:8.2f}s {ent:8.2f}s {pred:8.2f}s {ram:6.0f} MB")


if __name__ == "__main__":
    main()
