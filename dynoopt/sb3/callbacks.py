from __future__ import annotations

from pathlib import Path
from typing import Any

from stable_baselines3.common.callbacks import BaseCallback

from dynoopt.utils.jsonl import JsonlWriter


class EntCoefLinearScheduleCallback(BaseCallback):
    def __init__(self, *, ent_coef_start: float, ent_coef_end: float, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.ent_coef_start = float(ent_coef_start)
        self.ent_coef_end = float(ent_coef_end)

    def _on_step(self) -> bool:
        if self.model is None:
            return True
        progress = float(self.num_timesteps) / float(max(self.model._total_timesteps, 1))
        self.model.ent_coef = self.ent_coef_start * (1.0 - progress) + self.ent_coef_end * progress
        return True


class JsonlStepLoggerCallback(BaseCallback):
    """Writes per-environment step infos (window logs) to JSONL."""

    def __init__(self, path: str | Path, *, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.path = Path(path)
        self._writer: JsonlWriter | None = None

    def _on_training_start(self) -> None:
        self._writer = JsonlWriter(self.path)

    def _on_step(self) -> bool:
        if self._writer is None:
            return True
        infos = self.locals.get("infos", [])
        rewards = self.locals.get("rewards", None)
        for i, info in enumerate(infos):
            if not isinstance(info, dict):
                continue
            rec: dict[str, Any] = dict(info)
            if rewards is not None:
                try:
                    rec["reward"] = float(rewards[i])
                except Exception:
                    pass
            rec["sb3_num_timesteps"] = int(self.num_timesteps)
            rec["env_index"] = int(i)
            self._writer.write(rec)
        return True

    def _on_training_end(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

