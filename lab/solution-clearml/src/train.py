"""src/train.py — pipeline: data -> validasi -> train -> evaluasi -> QUALITY GATE -> registry (ClearML).

Jalankan dari folder lab (venv aktif, kredensial ClearML sudah diisi di .env):
    python -m src.train                                              # pakai config.yaml
    python -m src.train --n-estimators 200 --max-features 0.5        # eksperimen lain
    python -m src.train --max-depth 3                                # contoh model yang DITOLAK gate
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import warnings

from clearml import Task
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import load_config
from src.data import DataValidationError, file_hash, load_data, split, validate
from src.evaluate import QualityGateError, evaluate, format_rupiah, quality_gate
from src.registry import get_registry


def build_pipeline(params: dict, random_state: int) -> Pipeline:
    """Preprocessing + model dalam SATU objek -> disimpan sebagai SATU artifact (anti training-serving skew)."""
    prep = ColumnTransformer(
        [("kota", OneHotEncoder(handle_unknown="ignore"), ["kota"])], remainder="passthrough"
    )
    model = RandomForestRegressor(random_state=random_state, n_jobs=-1, **params)
    return Pipeline([("preprocess", prep), ("model", model)])


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _number(text: str):
    """'0.5' -> 0.5, '3' -> 3, 'sqrt' -> 'sqrt' (untuk argumen CLI)."""
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Latih model harga rumah + catat ke ClearML")
    ap.add_argument("--n-estimators", type=int)
    ap.add_argument("--max-depth", type=int)
    ap.add_argument("--max-features", type=_number)
    ap.add_argument("--max-mae", type=float, help="override batas quality gate (Rupiah)")
    ap.add_argument("--run-name", help="nama run (Task) di ClearML (default: dibuat dari parameter)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config()
    params = dict(cfg.model_params)
    for key in ("n_estimators", "max_depth", "max_features"):
        if getattr(args, key) is not None:
            params[key] = getattr(args, key)
    max_mae = args.max_mae or cfg.max_mae
    run_name = args.run_name or (
        f"rf{params['n_estimators']}-depth{params['max_depth']}-mf{params['max_features']}"
    )

    # 1-2. ambil + validasi data (berhenti di sini kalau datanya rusak)
    try:
        df = validate(load_data(cfg.data_path), min_rows=cfg.min_rows)
    except (DataValidationError, FileNotFoundError) as err:
        print(f"[DATA GAGAL] {err}")
        return 1
    X_train, X_test, y_train, y_test = split(df, cfg.test_size, cfg.random_state)

    # ClearML: SATU Task = SATU run
    registry = get_registry(cfg)
    task = Task.init(
        project_name=cfg.experiment,
        task_name=run_name,
        reuse_last_task_id=False,          # setiap run = task baru
        auto_connect_frameworks=False,     # kita catat manual (tidak ada hasil "ajaib" yang tak terduga)
        auto_connect_arg_parser=False,
        output_uri=True,                   # unggah artifact model ke file server ClearML
    )
    try:
        # 3. catat SEMUA yang dibutuhkan untuk mengulang run ini
        task.connect({**params, "random_state": cfg.random_state,
                      "test_size": cfg.test_size, "n_rows": len(df)}, name="parameter")
        task.connect({"git_sha": git_sha(), "data_hash": file_hash(cfg.data_path),
                      "max_mae": max_mae}, name="jejak")

        # 4-5. latih + ukur di test set yang sama untuk setiap run
        pipe = build_pipeline(params, cfg.random_state).fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test)
        logger = task.get_logger()
        for key, value in metrics.items():
            logger.report_single_value(key, value)
        print(f"\nRun '{run_name}': MAE {format_rupiah(metrics['mae'])} | "
              f"RMSE {format_rupiah(metrics['rmse'])} | R2 {metrics['r2']:.3f}")

        # 6. QUALITY GATE: gagal -> exception -> task FAILED, registry tidak pernah melihatnya
        quality_gate(metrics, max_mae)
        task.add_tags(["gate-passed"])

        # 7. lolos gate -> simpan model + daftarkan versi baru di registry
        version = registry.register(task, pipe, metrics, tags=["challenger"])
    except QualityGateError as err:
        task.add_tags(["gate-failed"])
        task.mark_failed(status_reason=str(err)[:200], force=True)
        print(f"[GATE GAGAL] {err}")
        print("             Model TIDAK didaftarkan. Task tetap tercatat di ClearML (status Failed).")
        return 1
    finally:
        task.close()

    # 8. versi baru = challenger. Kalau belum ada champion sama sekali, langsung jadi champion.
    registry.set_alias("challenger", version)
    print(f"[GATE LOLOS] MAE <= {format_rupiah(max_mae)} -> terdaftar sebagai "
          f"{cfg.model_name} v{version} (@challenger)")
    if registry.alias_version("champion") is None:
        registry.set_alias("champion", version)
        print(f"             Belum ada champion -> v{version} langsung jadi @champion")
    else:
        print("             Bandingkan & promosikan dengan: python scripts/promote.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
