from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    out: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def save_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def iter_records_by_episode(records: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group records by (task_id, seed)."""
    episodes: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        task_id = str(r.get("task_id", "unknown"))
        seed = str(r.get("seed", "0"))
        key = f"{task_id}/seed={seed}"
        episodes.setdefault(key, []).append(r)
    return episodes

