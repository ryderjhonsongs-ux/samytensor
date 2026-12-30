"""Mide hilos, MiniGPT e int8 en este equipo.

    python bench/medir_gpt.py
"""
import os
import platform
import time

from samytensor import Context, backend_info, hilos
from samytensor.transformers import MiniGPT


def cronometro(funcion, veces=5):
    funcion()                                   # calentamiento
    tiempos = []
    for _ in range(veces):
        t = time.perf_counter()
        funcion()
        tiempos.append(time.perf_counter() - t)
    return sorted(tiempos)[veces // 2] * 1000


def main():
    nucleos = os.cpu_count() or 1
    print(f"Equipo: {platform.machine()}, {nucleos} nucleos, {backend_info()['backend']}")

    print("\nmatmul 512x512 (ms)")
    ctx = Context(arena_bytes=1 << 23)
    a, b = ctx.randn(512, 512), ctx.randn(512, 512)

    def multiplicar():
        with ctx.step():
            a @ b

    base = None
    for n in sorted({1, 2, 4, min(nucleos, 8)}):
        hilos(n)
        ms = cronometro(multiplicar)
        base = base or ms
        print(f"  {n} hilos: {ms:8.1f}   ({base / ms:.2f}x)")

    texto = "la tortuga lee y la rana nada. " * 100
    for n in sorted({1, 4}):
        hilos(n)
        gpt = MiniGPT.desde_texto(texto, bloque=32, dim=64, cabezas=4, capas=2)
        gpt.entrenar(texto, pasos=1)
        print(f"\nMiniGPT ({gpt.parametros()} parametros), {n} hilos")
        print(f"  1 paso de entrenamiento: {cronometro(lambda: gpt.entrenar(texto, pasos=1)):8.1f} ms")
        escribir = lambda: gpt.generar("la tortuga lee y la rana nada. la ", 20, temperatura=0)
        print(f"  generar en float32:      {20000 / cronometro(escribir):8.1f} letras/s")
        gpt.cuantizar()
        print(f"  generar en int8:         {20000 / cronometro(escribir):8.1f} letras/s")


if __name__ == "__main__":
    main()
