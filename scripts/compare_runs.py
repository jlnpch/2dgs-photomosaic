#!/usr/bin/env python3
"""Compare les métriques de plusieurs runs (utile pour les ablations)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="Dossiers contenant metrics.json")
    args = parser.parse_args()

    rows = []
    keys = ["psnr_pov0", "ssim_pov0", "alpha_mean_pov0", "weight_sum_pov0",
            "unique_textures", "repeated_textures"]
    for run in args.runs:
        path = Path(run) / "metrics.json"
        if not path.exists():
            rows.append({"run": run, **{k: "?" for k in keys}})
            continue
        metrics = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"run": Path(run).name, **{k: metrics.get(k, "?") for k in keys}})

    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in keys}
    print("run".ljust(max(len("run"), *(len(r["run"]) for r in rows))), end="  ")
    for k in keys:
        print(k.ljust(widths[k]), end="  ")
    print()
    for row in rows:
        print(row["run"].ljust(max(len("run"), *(len(r["run"]) for r in rows))), end="  ")
        for k in keys:
            value = row[k]
            if isinstance(value, float):
                value = f"{value:.4f}"
            print(str(value).ljust(widths[k]), end="  ")
        print()


if __name__ == "__main__":
    main()
