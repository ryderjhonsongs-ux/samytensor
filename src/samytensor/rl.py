"""Aprendizaje por refuerzo: entornos, DQN y REINFORCE (sin dependencias)."""
from __future__ import annotations

import random
from collections import deque

from .modelo import Red


class Entorno:
    """Hereda de aqui para crear tus propios juegos."""

    n_estados: int
    n_acciones: int

    def reiniciar(self) -> list[float]:
        raise NotImplementedError

    def paso(self, accion: int) -> tuple[list[float], float, bool]:
        """Devuelve (estado, recompensa, terminado)."""
        raise NotImplementedError


class Rejilla(Entorno):
    """Ir de la esquina (0,0) a la opuesta. 0=arriba 1=abajo 2=izq 3=der."""

    n_acciones = 4

    def __init__(self, lado: int = 4) -> None:
        self.lado = lado
        self.n_estados = lado * lado
        self.x = self.y = 0

    def _estado(self) -> list[float]:
        e = [0.0] * self.n_estados
        e[self.y * self.lado + self.x] = 1.0
        return e

    def reiniciar(self) -> list[float]:
        self.x = self.y = 0
        return self._estado()

    def paso(self, accion: int) -> tuple[list[float], float, bool]:
        dx, dy = ((0, -1), (0, 1), (-1, 0), (1, 0))[accion]
        self.x = min(max(self.x + dx, 0), self.lado - 1)
        self.y = min(max(self.y + dy, 0), self.lado - 1)
        meta = self.x == self.y == self.lado - 1
        return self._estado(), 1.0 if meta else -0.01, meta


def _mejor(valores: list[float]) -> int:
    return max(range(len(valores)), key=valores.__getitem__)


class DQN:
    def __init__(self, n_estados: int, n_acciones: int, oculta: int = 32,
                 gamma: float = 0.95, taza: float = 0.01, memoria: int = 5000,
                 lote: int = 32, semilla: int = 1) -> None:
        capas, acts = [n_estados, oculta, n_acciones], ["relu", "lineal"]
        self.red = Red(capas, acts, semilla=semilla)
        self.objetivo = Red(capas, acts, semilla=semilla)
        self.memoria: deque = deque(maxlen=memoria)
        self.azar = random.Random(semilla)
        self.n_acciones = n_acciones
        self.gamma, self.taza, self.lote = gamma, taza, lote
        self.epsilon = 1.0
        self._pasos = 0

    def accion(self, estado: list[float], explorar: bool = True) -> int:
        if explorar and self.azar.random() < self.epsilon:
            return self.azar.randrange(self.n_acciones)
        return _mejor(self.red.predecir([estado])[0])

    def _aprender(self) -> None:
        if len(self.memoria) < self.lote:
            return
        lote = self.azar.sample(list(self.memoria), self.lote)
        estados = [t[0] for t in lote]
        y = self.red.predecir(estados)
        futuro = self.objetivo.predecir([t[3] for t in lote])
        for i, (_, a, r, _, fin) in enumerate(lote):
            y[i][a] = r if fin else r + self.gamma * max(futuro[i])
        self.red.entrenar(estados, y, vueltas=1, taza=self.taza)

    def entrenar(self, entorno: Entorno, episodios: int = 200, max_pasos: int = 100) -> list[float]:
        historial = []
        for _ in range(episodios):
            estado, total = entorno.reiniciar(), 0.0
            for _ in range(max_pasos):
                a = self.accion(estado)
                sig, r, fin = entorno.paso(a)
                self.memoria.append((estado, a, r, sig, fin))
                self._aprender()
                self._pasos += 1
                if self._pasos % 100 == 0:
                    self.objetivo.copiar_de(self.red)
                estado, total = sig, total + r
                if fin:
                    break
            self.epsilon = max(0.05, self.epsilon * 0.97)
            historial.append(total)
        return historial


class Reinforce:
    """Gradiente de politica."""

    def __init__(self, n_estados: int, n_acciones: int, oculta: int = 32,
                 gamma: float = 0.99, taza: float = 0.01, semilla: int = 1) -> None:
        self.red = Red([n_estados, oculta, n_acciones], ["tanh", "softmax"], semilla=semilla)
        self.azar = random.Random(semilla)
        self.n_acciones = n_acciones
        self.gamma, self.taza = gamma, taza

    def accion(self, estado: list[float], explorar: bool = True) -> int:
        probs = self.red.predecir([estado])[0]
        if not explorar:
            return _mejor(probs)
        return self.azar.choices(range(self.n_acciones), weights=probs)[0]

    def entrenar(self, entorno: Entorno, episodios: int = 500, max_pasos: int = 100) -> list[float]:
        historial = []
        for _ in range(episodios):
            estado = entorno.reiniciar()
            estados, acciones, premios = [], [], []
            for _ in range(max_pasos):
                a = self.accion(estado)
                sig, r, fin = entorno.paso(a)
                estados.append(estado)
                acciones.append(a)
                premios.append(r)
                estado = sig
                if fin:
                    break
            g, retornos = 0.0, []
            for r in reversed(premios):
                g = r + self.gamma * g
                retornos.append(g)
            retornos.reverse()
            media = sum(retornos) / len(retornos)
            desv = (sum((v - media) ** 2 for v in retornos) / len(retornos)) ** 0.5
            y = []
            for a, v in zip(acciones, retornos):
                fila = [0.0] * self.n_acciones
                fila[a] = (v - media) / (desv + 1e-6)
                y.append(fila)
            self.red.entrenar(estados, y, vueltas=1, taza=self.taza, perdida="cruzada")
            historial.append(sum(premios))
        return historial
