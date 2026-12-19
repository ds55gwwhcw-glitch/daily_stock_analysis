"""Maintenance preflight: verify existing research cache, never fetch or mutate it."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path("quant_research")
CODE_PATTERN = re.compile(r"^(sh|sz)\.\d{6}$")


def inspect(root: Path) -> dict:
    state = root / "state" / "full_v3"
    cache = root / "full_cache" / "daily"
    progress = json.loads((state / "progress.json").read_text(encoding="utf-8"))
    gate = json.loads((state / "repair_quality_gate.json").read_text(encoding="utf-8"))
    with (state / "history_manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    codes = [row["code"] for row in rows]
    if (not progress.get("completed") or gate.get("model_data_gate") != "PASS"
            or not codes or len(codes) != len(set(codes))
            or len(codes) != progress.get("universe_size")
            or len(codes) != gate.get("universe_size")
            or any(row["result"] != "ok" for row in rows)
            or any(not CODE_PATTERN.fullmatch(code) for code in codes)):
        raise RuntimeError("Historical manifest / completion gate is inconsistent")
    missing, invalid = [], []
    for code in codes:
        path = cache / (code.replace(".", "_") + ".parquet")
        if not path.is_file():
            missing.append(code)
            continue
        try:
            with path.open("rb") as handle:
                if path.stat().st_size < 12 or handle.read(4) != b"PAR1":
                    invalid.append(code)
                    continue
                handle.seek(-4, 2)
                if handle.read(4) != b"PAR1":
                    invalid.append(code)
        except OSError:
            invalid.append(code)
    return {
        "status": "PASS_CONTAINER_COVERAGE_ONLY" if not missing and not invalid else "BLOCKED",
        "expected": len(codes),
        "valid_containers": len(codes) - len(missing) - len(invalid),
        "missing_count": len(missing),
        "invalid_count": len(invalid),
        "missing_examples": missing[:25],
        "invalid_examples": invalid[:25],
        "market_freshness_verified": False,
        "price_quality_verified": False,
        "downloaded_or_repaired": False,
    }


def main():
    try:
        result = inspect(ROOT)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        result = {"status": "BLOCKED", "reason": str(exc),
                  "downloaded_or_repaired": False}
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    raise SystemExit(0 if result["status"] == "PASS_CONTAINER_COVERAGE_ONLY" else 1)


if __name__ == "__main__":
    main()
