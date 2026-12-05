"""src/registry.py — "Model Registry" di atas ClearML (dipakai train/promote/rollback/API/drift).

ClearML tidak punya konsep versi bernomor & alias seperti MLflow. Kita tiru pakai TAG pada objek Model:

    MLflow                               ClearML (di sini)
    -----------------------------------  ------------------------------------------
    registered model "harga-rumah"       Model dengan nama "harga-rumah" di project ClearML
    versi 1, 2, 3 ...                    tag "v1", "v2", "v3" ... (diberi nomor saat didaftarkan)
    alias @champion/@challenger/...      tag "champion" / "challenger" / "previous" (hanya SATU model per tag)
    mv.tags (promoted_at, dst.)          metadata Model (set_metadata)
    MAE dari run                         metadata "mae" di Model itu sendiri

Memindahkan alias = memindahkan tag. Model lama tetap utuh; tidak ada yang di-build ulang.
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

import requests
from clearml import Model, OutputModel, Task
from skops.io import dump as skops_dump
from skops.io import load as skops_load

from src.config import Config
from src.evaluate import format_rupiah

# Model disimpan dengan format "skops" (aman, bukan pickle). Pohon RandomForest perlu
# dinyatakan "dipercaya" secara eksplisit -> kita sendiri yang membuat file-nya.
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]

_VERSION_TAG = re.compile(r"v(\d+)")
ALIASES = ("champion", "challenger", "previous")


def _version_of(model: Model) -> str | None:
    for tag in model.tags or []:
        match = _VERSION_TAG.fullmatch(tag)
        if match:
            return match.group(1)
    return None


class Registry:
    def __init__(self, project: str, name: str) -> None:
        self.project = project
        self.name = name

    # ---------- baca ----------
    def models(self) -> list[Model]:
        """Semua versi model ini, urut dari v1 ke atas."""
        found = Model.query_models(project_name=self.project, model_name=self.name)
        found = [m for m in found if m.name == self.name and _version_of(m)]
        return sorted(found, key=lambda m: int(_version_of(m)))

    def get(self, version: str) -> Model | None:
        for m in self.models():
            if _version_of(m) == str(version):
                return m
        return None

    def alias_version(self, alias: str) -> str | None:
        """Versi yang sedang ditunjuk alias (mis. champion), atau None kalau alias belum ada."""
        holders = [m for m in self.models() if alias in (m.tags or [])]
        return _version_of(holders[-1]) if holders else None  # kalau ganda: ambil versi tertinggi

    def next_version(self) -> str:
        versions = [int(_version_of(m)) for m in self.models()]
        return str(max(versions, default=0) + 1)

    def version_mae(self, version: str) -> float | None:
        model = self.get(version)
        return model.get_metadata_casted("mae") if model else None

    # ---------- tulis ----------
    def register(self, task: Task, pipeline, metrics: dict, tags: list[str]) -> str:
        """Simpan pipeline sebagai artifact + daftarkan sebagai versi baru. Mengembalikan nomor versi."""
        version = self.next_version()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.skops"
            skops_dump(pipeline, path)
            out = OutputModel(task=task, name=self.name, framework="ScikitLearn",
                              tags=[f"v{version}", *tags])
            out.update_weights(weights_filename=str(path), auto_delete_file=False, async_enable=False)
        for key, value in metrics.items():
            out.set_metadata(key, str(value), v_type="float")
        return version

    def set_alias(self, alias: str, version: str) -> None:
        """Pindahkan alias ke versi ini (cabut dari pemegang lama, pasang di yang baru)."""
        target = self.get(version)
        if target is None:
            raise ValueError(f"{self.name} v{version} tidak ada di registry")
        if alias not in (target.tags or []):
            target.tags = sorted({*(target.tags or []), alias})
        for m in self.models():
            if m.id != target.id and alias in (m.tags or []):
                m.tags = [t for t in m.tags if t != alias]

    def annotate(self, version: str, **fields: str) -> None:
        """Catatan audit di versi model (promoted_at, rollback_reason, ...)."""
        model = self.get(version)
        for key, value in fields.items():
            model.set_metadata(key, str(value))

    def print(self) -> None:
        """Tabel ringkas: versi, MAE, alias."""
        print(f"\nRegistry '{self.name}' (project ClearML '{self.project}'):")
        for m in self.models():
            mae = m.get_metadata_casted("mae")
            mae_txt = format_rupiah(mae) if mae is not None else "-"
            aliases = " ".join("@" + a for a in ALIASES if a in (m.tags or []))
            print(f"  v{_version_of(m):<3} MAE {mae_txt:<14} {aliases}")


def get_registry(cfg: Config) -> Registry:
    return Registry(project=cfg.experiment, name=cfg.model_name)


def load_model(model: Model):
    """Unduh artifact model dari ClearML (di-cache lokal) lalu muat dengan skops."""
    return skops_load(model.get_local_copy(raise_on_error=True), trusted=TRUSTED_TYPES)


def model_task_id(model: Model) -> str | None:
    return getattr(model, "task", None) or None


def reload_api(api_url: str, expected_version: str) -> bool:
    """Minta API memuat ulang @champion, lalu pastikan /health melaporkan versi yang diharapkan."""
    try:
        requests.post(f"{api_url}/admin/reload", timeout=60).raise_for_status()
        served = requests.get(f"{api_url}/health", timeout=10).json().get("model_version")
    except requests.RequestException as err:
        print(f"[PERINGATAN] API di {api_url} tidak bisa dihubungi ({err.__class__.__name__}).")
        print("             Alias sudah dipindah; API akan memuatnya saat start/reload berikutnya.")
        return True
    if str(served) != str(expected_version):
        print(f"[GAGAL] API melayani v{served}, padahal seharusnya v{expected_version}.")
        return False
    print(f"[OK] API sekarang melayani v{served}  (cek: {api_url}/health)")
    return True
