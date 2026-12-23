"""Persistencia simple de pesos para samytensor (sin numpy)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from .core import Context, Tensor


def save_weights(path: str | Path, tensors: Dict[str, Tensor]) -> None:
    payload = {
        name: {
            "shape": list(t.shape),
            "requires_grad": t.requires_grad,
            "data": t.to_list(),
        }
        for name, t in tensors.items()
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_weights(path: str | Path, ctx: Context) -> Dict[str, Tensor]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    loaded: Dict[str, Tensor] = {}
    for name, item in raw.items():
        loaded[name] = ctx.tensor(
            item["data"],
            requires_grad=bool(item.get("requires_grad", False)),
            ephemeral=False,
        )
    return loaded
