"""app/model_loader.py — ambil model @champion dari ClearML (registry berbasis tag), bukan file .joblib."""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Any

from src.config import load_config
from src.registry import Registry, load_model, model_task_id

MODEL_NAME = os.getenv("MODEL_NAME", "harga-rumah")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")

log = logging.getLogger("api.model")


@dataclass
class LoadedModel:
    model: Any          # sklearn Pipeline (preprocessing + RandomForest)
    version: str
    run_id: str | None  # id Task ClearML yang melatih model ini


def load_champion(name: str = MODEL_NAME,
                  alias: str = MODEL_ALIAS) -> LoadedModel:
    # alamat server & kunci dari env CLEARML_API_HOST / CLEARML_API_ACCESS_KEY / CLEARML_API_SECRET_KEY
    registry = Registry(project=load_config().experiment, name=name)
    # 1) "champion itu versi berapa?"
    version = registry.alias_version(alias)
    if version is None:
        raise LookupError(f"belum ada model dengan alias '{alias}' di registry")
    # 2) muat versi PERSIS itu (bukan "yang terbaru")
    entry = registry.get(version)
    return LoadedModel(model=load_model(entry), version=version, run_id=model_task_id(entry))


class ModelStore:
    """Menyimpan model yang sedang melayani; bisa diganti saat runtime (reload) tanpa restart."""

    def __init__(self) -> None:
        self.current: LoadedModel | None = None
        self.last_error: str | None = None
        self._lock = threading.Lock()

    def reload(self) -> tuple[str | None, str]:
        new = load_champion()  # kalau gagal -> exception, model lama tetap melayani
        with self._lock:
            old = self.current
            self.current = new
            self.last_error = None
        return (old.version if old else None), new.version

    def try_load(self) -> None:
        """Dipanggil saat startup. Registry kosong / ClearML tak terjangkau -> API tetap hidup (503 di /predict)."""
        try:
            _, version = self.reload()
            log.info("model_loaded", extra={"fields": {"model_name": MODEL_NAME, "alias": MODEL_ALIAS,
                                                       "model_version": version}})
        except Exception as err:  # noqa: BLE001 — sengaja: API harus tetap bisa start
            self.last_error = f"{err.__class__.__name__}: {err}"[:300]
            log.error("model_load_failed", extra={"fields": {"model_name": MODEL_NAME, "alias": MODEL_ALIAS,
                                                             "error": self.last_error}})
