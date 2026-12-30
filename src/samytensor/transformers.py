"""Un GPT pequeno: aprende de un texto letra por letra y luego escribe.

    from samytensor.transformers import MiniGPT

    gpt = MiniGPT.desde_texto(texto)
    gpt.entrenar(texto, pasos=500)
    print(gpt.generar("La ", 100))
"""
from __future__ import annotations

import ctypes
import json
import math
import random
from array import array
from pathlib import Path

from .core import _LIB, AdamW, Context, Tensor


class MiniGPT:
    def __init__(self, letras: str, bloque: int = 32, dim: int = 64, cabezas: int = 4,
                 capas: int = 2, semilla: int = 1) -> None:
        if len(set(letras)) != len(letras) or len(letras) < 2:
            raise ValueError("letras debe tener al menos 2 caracteres, sin repetir")
        if min(bloque, dim, cabezas, capas) < 1 or dim % cabezas:
            raise ValueError("bloque, dim, cabezas y capas deben ser positivos, y dim divisible entre cabezas")
        self.letras = letras
        self.indice = {c: i for i, c in enumerate(letras)}
        self.bloque, self.dim, self.cabezas, self.capas = bloque, dim, cabezas, capas
        self._azar = random.Random(semilla)
        self._int8: dict | None = None

        v, d = len(letras), dim
        # Los pesos viven en su propio contexto; los pasos usan el mismo y se rebobinan
        self._formas = {"tabla": (v, d), "posicion": (bloque, d)}
        for c in range(capas):
            self._formas.update({
                f"n1g{c}": (1, d), f"n1b{c}": (1, d),
                f"qkv{c}": (d, 3 * d), f"qkvb{c}": (1, 3 * d),
                f"sal{c}": (d, d), f"salb{c}": (1, d),
                f"n2g{c}": (1, d), f"n2b{c}": (1, d),
                f"f1{c}": (d, 4 * d), f"f1b{c}": (1, 4 * d),
                f"f2{c}": (4 * d, d), f"f2b{c}": (1, d),
            })
        self._formas.update({"ng": (1, d), "nb": (1, d), "fin": (d, v), "finb": (1, v)})
        self._contexto(1, semilla)

    # ---- memoria ----
    def parametros(self) -> int:
        return sum(f * c for f, c in self._formas.values())

    def _bytes_de_paso(self, filas: int, entrenando: bool) -> int:
        por_fila = self.dim * (8 + 28 * self.capas) + 2 * len(self.letras) + 64
        return filas * por_fila * 4 * (2 if entrenando else 1) + (1 << 20)

    def _contexto(self, filas: int, semilla: int = 1, entrenando: bool = False) -> None:
        """(Re)crea la arena conservando los pesos."""
        previos = {n: t.to_list() for n, t in self.p.items()} if hasattr(self, "p") else None
        if previos is not None:
            self.ctx.close()
        self._filas = filas
        self._con_gradiente = entrenando
        arena = self.parametros() * 8 + len(self._formas) * 256 + self._bytes_de_paso(filas, entrenando)
        self.ctx = Context(arena_bytes=arena, max_ops=64 + 40 * self.capas)
        self.ctx.seed(semilla)
        self.p: dict[str, Tensor] = {}
        for nombre, (f, c) in self._formas.items():
            if previos is not None:
                t = self.ctx.tensor(previos[nombre], requires_grad=True)
            elif nombre[:3] in ("n1g", "n2g") or nombre == "ng":
                t = self.ctx.tensor([[1.0] * c], requires_grad=True)
            elif f == 1:
                t = self.ctx.zeros(f, c, requires_grad=True)
            else:
                escala = 0.02 if f in (len(self.letras), self.bloque) and nombre in ("tabla", "posicion") else 1.0 / math.sqrt(f) * 0.5
                t = self.ctx.randn(f, c, scale=escala, requires_grad=True)
            self.p[nombre] = t
        self._opt: AdamW | None = None

    def _asegurar(self, filas: int, entrenando: bool) -> None:
        if filas > self._filas or (entrenando and not self._con_gradiente):
            opt = self._opt
            self._contexto(max(filas, self._filas), entrenando=entrenando or self._con_gradiente)
            if opt is not None:          # el momento de AdamW se conserva
                opt.params = list(self.p.values())
                self._opt = opt

    # ---- calculo ----
    def _lineal(self, x: Tensor, nombre: str, sesgo: str) -> Tensor:
        if self._int8 is not None:
            pesos, escalas, k, n = self._int8[nombre]
            y = x._wrap(_LIB.st_matmul_i8(self.ctx._ptr, x._ptr, pesos, escalas, k, n), "matmul_i8")
        else:
            y = x @ self.p[nombre]
        return y.add_bias(self.p[sesgo])

    def _norma(self, x: Tensor, g: str, b: str) -> Tensor:
        return x.norma().escalar_columnas(self.p[g]).add_bias(self.p[b])

    def _logits(self, ids: list[int], largo: int) -> Tensor:
        """ids: secuencias de `largo` letras, una detras de otra."""
        posiciones = list(range(largo)) * (len(ids) // largo)
        x = self.p["tabla"].filas(ids) + self.p["posicion"].filas(posiciones)
        for c in range(self.capas):
            qkv = self._lineal(self._norma(x, f"n1g{c}", f"n1b{c}"), f"qkv{c}", f"qkvb{c}")
            x = x + self._lineal(qkv.atencion(self.cabezas, largo), f"sal{c}", f"salb{c}")
            h = self._lineal(self._norma(x, f"n2g{c}", f"n2b{c}"), f"f1{c}", f"f1b{c}").relu()
            x = x + self._lineal(h, f"f2{c}", f"f2b{c}")
        return self._lineal(self._norma(x, "ng", "nb"), "fin", "finb")

    def codificar(self, texto: str) -> list[int]:
        try:
            return [self.indice[c] for c in texto]
        except KeyError as e:
            raise ValueError(f"La letra {e.args[0]!r} no estaba en el texto de entrenamiento") from None

    def _objetivo(self, ids: list[int]):
        v = len(self.letras)
        plano = array("f", bytes(4 * len(ids) * v))
        for i, c in enumerate(ids):
            plano[i * v + c] = 1.0
        return memoryview(plano).cast("B").cast("f", [len(ids), v])

    def entrenar(self, texto: str, pasos: int = 500, lote: int = 16, taza: float = 0.003,
                 cada: int = 0) -> float:
        """Aprende de texto. Con cada=50 muestra la perdida cada 50 pasos."""
        datos = self.codificar(texto)
        T = self.bloque
        if len(datos) <= T:
            raise ValueError(f"El texto debe tener mas de {T} letras (el bloque)")
        if pasos < 1 or lote < 1:
            raise ValueError("pasos y lote deben ser 1 o mas")
        self._int8 = None                       # al entrenar, los int8 quedan viejos
        self._asegurar(lote * T, entrenando=True)
        if self._opt is None:
            self._opt = AdamW(list(self.p.values()), lr=taza)
        self._opt.lr = float(taza)
        perdida = 0.0
        for paso in range(1, pasos + 1):
            entrada: list[int] = []
            meta: list[int] = []
            for _ in range(lote):
                i = self._azar.randrange(len(datos) - T)
                entrada += datos[i:i + T]
                meta += datos[i + 1:i + T + 1]
            with self.ctx.step():
                self._opt.zero_grad()
                objetivo = self.ctx.tensor(self._objetivo(meta), ephemeral=True)
                error = self._logits(entrada, T).softmax_cross_entropy(objetivo)
                perdida = error.item()
                error.backward()
                self._opt.step()
            if cada and paso % cada == 0:
                print(f"paso {paso}: perdida {perdida:.3f}")
        return perdida

    def generar(self, inicio: str, cuantas: int = 100, temperatura: float = 0.8,
                semilla: int | None = None) -> str:
        """Continua el texto. temperatura 0 = siempre la letra mas probable."""
        if not inicio:
            raise ValueError("inicio no puede estar vacio")
        azar = random.Random(semilla) if semilla is not None else self._azar
        ids = self.codificar(inicio)
        self._asegurar(self.bloque, entrenando=False)
        for _ in range(cuantas):
            contexto = ids[-self.bloque:]
            with self.ctx.step():
                ultima = self._logits(contexto, len(contexto)).to_list()[-1]
            if temperatura <= 0:
                sig = ultima.index(max(ultima))
            else:
                m = max(ultima)
                pesos = [math.exp((x - m) / temperatura) for x in ultima]
                sig = azar.choices(range(len(pesos)), weights=pesos)[0]
            ids.append(sig)
        return "".join(self.letras[i] for i in ids)

    # ---- int8 ----
    def cuantizar(self) -> int:
        """Pasa las matrices a int8 para generar. Devuelve los bytes que ocupan.

        Los pesos float32 se conservan en memoria (para seguir entrenando) y
        guardar() sigue escribiendo float32.
        """
        self._int8 = {}
        total = 0
        for nombre, (k, n) in self._formas.items():
            if k == 1 or nombre in ("tabla", "posicion"):
                continue
            filas = self.p[nombre].to_list()
            pesos = (ctypes.c_int8 * (k * n))()
            escalas = (ctypes.c_float * n)()
            for j, columna in enumerate(zip(*filas)):
                e = max(map(abs, columna)) / 127 or 1.0
                escalas[j] = e
                pesos[j * k:(j + 1) * k] = [round(x / e) for x in columna]
            self._int8[nombre] = (pesos, escalas, k, n)
            total += k * n + 4 * n
        return total

    # ---- archivos ----
    def guardar(self, ruta: str) -> None:
        datos = {
            "config": {"letras": self.letras, "bloque": self.bloque, "dim": self.dim,
                       "cabezas": self.cabezas, "capas": self.capas},
            "pesos": {n: t.to_list() for n, t in self.p.items()},
        }
        Path(ruta).write_text(json.dumps(datos), encoding="utf-8")

    @classmethod
    def abrir(cls, ruta: str) -> "MiniGPT":
        datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
        gpt = cls(**datos["config"])
        for n, t in gpt.p.items():
            t.set_data(datos["pesos"][n])
        return gpt

    @classmethod
    def desde_texto(cls, texto: str, **opciones) -> "MiniGPT":
        return cls("".join(sorted(set(texto))), **opciones)
