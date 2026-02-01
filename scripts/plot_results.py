from __future__ import annotations

import sys
import argparse
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np


def _load_summary(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=str, default=None, help="Eval run dir (contains summary.csv). Defaults to latest in results/.")
    args = p.parse_args()

    if args.run_dir is None:
        results = Path("results")
        candidates = sorted(results.glob("*/summary.csv"), key=lambda p: p.stat().st_mtime)
        if not candidates:
            raise SystemExit("No summary.csv found under results/. Run scripts/eval.py first or pass --run-dir.")
        run_dir = candidates[-1].parent
    else:
        run_dir = Path(args.run_dir)
    summary_path = run_dir / "summary.csv"
    rows = _load_summary(summary_path)

    by_task_method_final = defaultdict(list)
    by_task_method_auc = defaultdict(list)
    by_task_method_div = defaultdict(list)
    for r in rows:
        key = (r["task_id"], r["method"])
        by_task_method_final[key].append(float(r["final_val_loss"]))
        by_task_method_auc[key].append(float(r["auc_val_loss"]))
        by_task_method_div[key].append(1.0 if r.get("diverged", "False") in ("True", "true", "1") else 0.0)

    tasks = sorted({t for (t, _m) in by_task_method_final.keys()})
    methods = sorted({m for (_t, m) in by_task_method_final.keys()})

    outdir = run_dir / "plots"
    outdir.mkdir(parents=True, exist_ok=True)

    def _barplot(metric_name: str, data: dict[tuple[str, str], list[float]], ylabel: str, fname: str) -> None:
        fig, axs = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 4), constrained_layout=True)
        if len(tasks) == 1:
            axs = [axs]

        for ax, task in zip(axs, tasks):
            means = []
            stds = []
            for method in methods:
                vals = data.get((task, method), [])
                means.append(np.mean(vals) if vals else np.nan)
                stds.append(np.std(vals) if vals else 0.0)
            x = np.arange(len(methods))
            ax.bar(x, means, yerr=stds, capsize=3)
            ax.set_title(task)
            ax.set_xticks(x, methods, rotation=30, ha="right")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.2, axis="y")

        fig.suptitle(metric_name)
        fig.savefig(outdir / fname, dpi=160)
        plt.close(fig)

    _barplot("Final val loss", by_task_method_final, "Final val loss (lower better)", "final_val_loss.png")
    _barplot("Val loss AUC", by_task_method_auc, "AUC (lower better)", "auc_val_loss.png")
    _barplot("Divergence rate", by_task_method_div, "diverged (mean over seeds)", "divergence_rate.png")

    print(str(outdir))


if __name__ == "__main__":
    main()
