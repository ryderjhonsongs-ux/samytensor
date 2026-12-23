from __future__ import annotations

from .core import AdamW, Context, Tensor
from .io import load_weights, save_weights

_ACT_MAP = {
    "tanh": "tanh",
    "relu": "relu",
    "sig": "sigmoid",
    "sigmoid": "sigmoid",
    "softmax": "softmax",
    "lineal": None,
    "linear": None,
    None: None,
}


class Red:
    """Fachada simple sobre samytensor: sin Context ni step() en tus scripts."""

    def __init__(
        self,
        capas: list[int],
        activaciones: list[str | None] | None = None,
        peso_l2: float = 0.0,
        semilla: int = 1,
        arena_bytes: int | None = None,
        max_ops: int | None = None,
    ) -> None:
        if len(capas) < 2:
            raise ValueError("capas debe tener al menos entrada y salida")

        n_capas = len(capas) - 1
        if activaciones is None:
            acts = ["tanh"] * (n_capas - 1) + ["sigmoid"]
        else:
            if len(activaciones) != n_capas:
                raise ValueError("activaciones debe tener len(capas) - 1 elementos")
            acts = [_ACT_MAP.get(a, a) for a in activaciones]

        self.capas = list(capas)
        self.activaciones = acts
        self.peso_l2 = float(peso_l2)
        self.semilla = int(semilla)

        self._arena_fija = arena_bytes is not None
        self._ops_fijo = max_ops is not None

        base_arena, base_ops = self._estimar_capacidad(1)
        self.arena_bytes = int(arena_bytes) if arena_bytes is not None else base_arena
        self.max_ops = int(max_ops) if max_ops is not None else base_ops

        self._cerrado = False
        self._construir_contexto_y_pesos()

    def _estimar_capacidad(self, n_muestras: int) -> tuple[int, int]:
        n = max(1, int(n_muestras))
        ancho_total = sum(self.capas)
        parametros = sum(
            self.capas[i] * self.capas[i + 1] + self.capas[i + 1]
            for i in range(len(self.capas) - 1)
        )
        bytes_lote = n * ancho_total * 4 * 12
        bytes_params = parametros * 4 * 8
        arena_req = max(2 * 1024 * 1024, bytes_lote + bytes_params)
        ops_req = max(4096, (len(self.capas) - 1) * 512 + n * 2)
        return arena_req, ops_req

    def _construir_contexto_y_pesos(self) -> None:
        self.ctx = Context(arena_bytes=self.arena_bytes, max_ops=self.max_ops)
        self.ctx.seed(self.semilla)
        self.pesos: list[Tensor] = []
        self.sesgos: list[Tensor] = []
        self.params: list[Tensor] = []

        for i in range(len(self.capas) - 1):
            in_dim = self.capas[i]
            out_dim = self.capas[i + 1]
            w = self.ctx.randn(in_dim, out_dim, scale=0.1, requires_grad=True)
            b = self.ctx.zeros(1, out_dim, requires_grad=True)
            self.pesos.append(w)
            self.sesgos.append(b)
            self.params.extend([w, b])

    def _exportar_mapa_tensores(self) -> dict[str, Tensor]:
        mapa: dict[str, Tensor] = {}
        for i, (w, b) in enumerate(zip(self.pesos, self.sesgos)):
            mapa[f"w{i}"] = w
            mapa[f"b{i}"] = b
        return mapa

    def _aplicar_mapa_tensores(self, mapa: dict[str, Tensor]) -> None:
        n_capas = len(self.capas) - 1
        nuevos_pesos: list[Tensor] = []
        nuevos_sesgos: list[Tensor] = []
        nuevos_params: list[Tensor] = []

        for i in range(n_capas):
            w_src = mapa[f"w{i}"]
            b_src = mapa[f"b{i}"]
            w = self.ctx.tensor(w_src.to_list(), requires_grad=True)
            b = self.ctx.tensor(b_src.to_list(), requires_grad=True)
            nuevos_pesos.append(w)
            nuevos_sesgos.append(b)
            nuevos_params.extend([w, b])

        self.pesos = nuevos_pesos
        self.sesgos = nuevos_sesgos
        self.params = nuevos_params

    def _asegurar_capacidad(self, n_muestras: int, snapshot: dict[str, Tensor] | None = None) -> None:
        arena_req, ops_req = self._estimar_capacidad(n_muestras)
        nueva_arena = self.arena_bytes if self._arena_fija else max(self.arena_bytes, arena_req)
        nuevas_ops = self.max_ops if self._ops_fijo else max(self.max_ops, ops_req)

        if nueva_arena > self.arena_bytes or nuevas_ops > self.max_ops or self._cerrado:
            captura = snapshot if snapshot is not None else self._exportar_mapa_tensores()
            datos_prev = {k: (v.to_list(), v.shape) for k, v in captura.items()}
            self.arena_bytes = nueva_arena
            self.max_ops = nuevas_ops
            self.cerrar()
            self._cerrado = False
            self.ctx = Context(arena_bytes=self.arena_bytes, max_ops=self.max_ops)
            self.ctx.seed(self.semilla)
            self.pesos = []
            self.sesgos = []
            self.params = []
            for i in range(len(self.capas) - 1):
                vals_w, _ = datos_prev[f"w{i}"]
                vals_b, _ = datos_prev[f"b{i}"]
                w = self.ctx.tensor(vals_w, requires_grad=True)
                b = self.ctx.tensor(vals_b, requires_grad=True)
                self.pesos.append(w)
                self.sesgos.append(b)
                self.params.extend([w, b])

    def _forward_en_paso(self, x_t: Tensor) -> Tensor:
        h = x_t
        for i, (w, b) in enumerate(zip(self.pesos, self.sesgos)):
            h = (h @ w).add_bias(b)
            act = self.activaciones[i]
            if act == "tanh":
                h = h.tanh()
            elif act == "relu":
                h = h.relu()
            elif act == "sigmoid":
                h = h.sigmoid()
            elif act == "softmax":
                h = h.softmax()
        return h

    def _limpiar_gradientes(self) -> None:
        for p in self.params:
            p.zero_grad()

    def entrenar(
        self,
        x_datos: list[list[float]],
        y_datos: list[list[float]],
        vueltas: int = 1000,
        taza: float = 0.01,
        optimizador: str = "adamw",
    ) -> float:
        self._asegurar_capacidad(len(x_datos))

        opt_name = optimizador.lower()
        opt = AdamW(self.params, lr=taza, weight_decay=self.peso_l2) if opt_name == "adamw" else None

        x_t = self.ctx.tensor(x_datos)
        y_t = self.ctx.tensor(y_datos)

        ultimo_loss = 0.0
        try:
            for _ in range(int(vueltas)):
                with self.ctx.step():
                    self._limpiar_gradientes()
                    pred = self._forward_en_paso(x_t)
                    loss_t = pred.mse(y_t)
                    ultimo_loss = float(loss_t.item())
                    loss_t.backward()
                    if opt is not None:
                        opt.step()
                    else:
                        for p in self.params:
                            p.sgd(taza)
        finally:
            if opt is not None:
                opt.close()
        return ultimo_loss

    def predecir(self, x_datos: list[list[float]]) -> list[list[float]]:
        self._asegurar_capacidad(len(x_datos))
        x_t = self.ctx.tensor(x_datos)
        with self.ctx.step():
            pred = self._forward_en_paso(x_t)
            return pred.to_list()

    def guardar(self, ruta: str) -> None:
        save_weights(ruta, self._exportar_mapa_tensores())

    def cargar(self, ruta: str) -> None:
        mapa = load_weights(ruta, self.ctx)
        self._aplicar_mapa_tensores(mapa)

    def cerrar(self) -> None:
        if not self._cerrado and hasattr(self, "ctx") and self.ctx is not None:
            self.ctx.close()
            self._cerrado = True
