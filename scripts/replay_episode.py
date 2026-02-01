from __future__ import annotations

import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dynoopt.analysis.logs import load_jsonl
from dynoopt.analysis.plots import plot_episode_replay, plot_policy_fingerprint


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=str, required=True, help="Path to per-episode JSONL log.")
    p.add_argument("--outdir", type=str, default=None)
    args = p.parse_args()

    records = load_jsonl(args.log)
    outdir = Path(args.outdir) if args.outdir else Path(args.log).parent
    outdir.mkdir(parents=True, exist_ok=True)

    plot_episode_replay(records, out_path=outdir / "episode_replay.png", title=Path(args.log).stem)
    plot_policy_fingerprint(records, out_path=outdir / "policy_fingerprint.png", title=Path(args.log).stem)
    print(str(outdir))


if __name__ == "__main__":
    main()
