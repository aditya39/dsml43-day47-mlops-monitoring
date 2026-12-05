"""scripts/rollback.py — kembalikan @champion ke versi sebelumnya. Hitungan detik, tanpa build ulang.

    python scripts/rollback.py                    # @champion -> @previous
    python scripts/rollback.py --to 1 --reason "MAE live naik 3x"
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # supaya bisa import src.*

from src.config import load_config  # noqa: E402
from src.registry import get_registry, reload_api  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--to", help="versi tujuan (default: @previous)")
    ap.add_argument("--reason", default="rollback manual")
    ap.add_argument("--api-url", default=os.getenv("API_URL", "http://localhost:8000"))
    args = ap.parse_args()

    cfg = load_config()
    registry = get_registry(cfg)
    current = registry.alias_version("champion")
    target = args.to or registry.alias_version("previous")
    if target is None:
        print("[GAGAL] Tidak ada @previous. Sebutkan versinya: python scripts/rollback.py --to 1")
        return 1
    if target == current:
        print(f"v{target} sudah @champion. Tidak ada yang berubah.")
        return 0

    # Rollback = memindahkan label. Model lama masih utuh di registry, tidak ada yang di-build ulang.
    if registry.get(target) is None:
        print(f"[GAGAL] Versi v{target} tidak ada di registry.")
        registry.print()
        return 1
    registry.set_alias("champion", target)
    if current:
        registry.set_alias("previous", current)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        registry.annotate(current, rolled_back_at=now, rollback_reason=args.reason)
    print(f"[OK] ROLLBACK @champion: v{current} -> v{target}")
    registry.print()
    return 0 if reload_api(args.api_url, target) else 1


if __name__ == "__main__":
    sys.exit(main())
