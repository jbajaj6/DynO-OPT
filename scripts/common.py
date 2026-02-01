from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any

from dynoopt.utils.config import load_yaml, save_yaml


def make_run_id(prefix: str) -> str:
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{prefix}"


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def make_results_run_dir(run_id: str) -> Path:
    return ensure_dir(Path("results") / run_id)


def load_env_config(path: str) -> dict[str, Any]:
    return load_yaml(path)


def save_run_configs(run_dir: Path, *, env_cfg: dict[str, Any] | None = None, ppo_cfg: dict[str, Any] | None = None) -> None:
    if env_cfg is not None:
        save_yaml(env_cfg, run_dir / "env_config.yaml")
    if ppo_cfg is not None:
        save_yaml(ppo_cfg, run_dir / "ppo_config.yaml")

