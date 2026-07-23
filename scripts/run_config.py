from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--script", type=Path, required=True, help="Script to run (e.g. scripts/run_bench_single.py)")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise SystemExit("Config must be a YAML mapping")

    cmd = [sys.executable, str(args.script)]
    for k, v in cfg.items():
        flag = "--" + str(k).replace("_", "-")
        cmd.extend([flag, str(v)])

    print("Running:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()

