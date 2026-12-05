# Day 47 — varian ClearML (`solution-clearml`)

Salinan `../solution` dengan **ClearML menggantikan MLflow**. Yang tidak berubah: FastAPI, log JSON, metrik
Prometheus, dashboard Grafana, quality gate, promote/rollback, laporan drift. Yang berubah: tracking dan registry
sekarang di **ClearML hosted** (akun community di app.clear.ml), jadi service `mlflow` hilang dari
`docker-compose.yml` (tinggal `api`, `prometheus`, `grafana`).

## Pemetaan MLflow → ClearML

| Konsep | MLflow (`solution`) | ClearML (folder ini) |
|---|---|---|
| Satu run | `mlflow.start_run` | satu `Task` (`Task.init`) |
| Param / metrik | `log_params` / `log_metrics` | `task.connect(dict)` / `logger.report_single_value` |
| Model tersimpan | `log_model` (skops) | `OutputModel.update_weights` (file skops, di file server ClearML) |
| Versi bernomor | otomatis (1, 2, 3) | tag `v1`, `v2`, ... (diberi nomor di `src/registry.py`) |
| Alias `@champion`/`@challenger`/`@previous` | alias registry | tag `champion` / `challenger` / `previous`, hanya satu model per tag |
| Catatan promote / rollback | tag versi model | metadata Model |
| API memuat model | `models:/harga-rumah/<versi>` | query Model bertag `champion`, unduh, `skops.load` |

Semua logika "registry" ada di satu file: [`src/registry.py`](src/registry.py). Script `train`, `promote`,
`rollback`, `drift_report`, dan `app/model_loader.py` hanya memanggilnya.

## Persiapan

1. Di app.clear.ml: **Settings → Workspace → Create new credentials**. Salin access key & secret key.
2. `cp .env.example .env`, lalu isi `CLEARML_API_ACCESS_KEY` dan `CLEARML_API_SECRET_KEY`. File `.env` ada di `.gitignore`.
   Alternatif untuk script di laptop: `clearml-init` (menulis `~/clearml.conf`). Container tetap butuh `.env`.
3. Python 3.11, venv, lalu `python -m pip install -r requirements.txt`.

## Jalankan

```bash
python make_dataset.py
python make_dataset.py --scenario live --n 500 --out data/live_normal.csv
python make_dataset.py --scenario drift --n 500 --out data/live_drift.csv

python -m src.train                              # v1 -> langsung @champion (cek hasilnya di tab Models di ClearML)
docker compose up -d --build                     # api + prometheus + grafana
python scripts/smoke_test.py

python -m src.train --n-estimators 200 --max-features 0.5   # v2 -> @challenger
python scripts/promote.py                        # API ganti model, tanpa build ulang
python scripts/rollback.py --reason "latihan rollback"

python scripts/traffic.py --scenario live --n 300 --invalid 0.05
python scripts/drift_report.py --current data/live_drift.csv
```

Langkah dan checkpoint lainnya sama dengan [`../README.md`](../README.md); abaikan bagian yang menyebut container `mlflow`.

## Catatan keamanan informasi (ISMS)

- **Data keluar dari laptop.** ClearML hosted menyimpan nama task, parameter, metrik, **file model**, dan alamat repo
  git di server ClearML. Dataset di lab ini sintetis, jadi aman. **Untuk data atau proyek sungguhan** (termasuk yang
  tunduk ISMS atau standar Kemhan), jangan pakai hosted community; pakai ClearML self-hosted di jaringan sendiri.
- `src/config.py` menyetel `CLEARML_VCS_DIFF` kosong supaya `git diff` kode yang belum di-commit **tidak diunggah**
  (perilaku bawaan ClearML adalah mengunggahnya). Sudah diuji: tanpa setelan ini diff terkirim, dengan setelan ini kosong.
- Kunci API hanya lewat `.env` atau `~/clearml.conf`. Jangan di-commit, jangan ditempel ke chat atau log.
- Endpoint `/admin/reload` tetap tanpa auth seperti di `solution`; hanya dibuka di `127.0.0.1`.

## Batasan yang perlu diketahui

- ClearML tidak punya alias atomik. Saat promote ada jeda sepersekian detik ketika dua model bertag `champion`;
  loader memilih versi tertinggi. Rollback di jendela itu bisa sesaat memuat versi yang salah, jadi cek `/health` setelahnya
  (script sudah melakukannya lewat `reload_api`).
- Tidak ada `model signature` seperti MLflow; validasi input tetap lewat `app/schemas.py`.
- Batas penyimpanan dan jumlah request akun community mengikuti kebijakan ClearML; cek di akun Anda.
