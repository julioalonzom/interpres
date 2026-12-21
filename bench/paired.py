"""Paired work-clustered bootstrap comparison between two `interpres score --json` outputs.

Usage:
    uv run python bench/paired.py runs/base_a.score.json runs/base_b.score.json
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


def paired_bootstrap(
    path_a: Path,
    path_b: Path,
    *,
    metric: str = "chrf_plain",
    n_boot: int = 5000,
    seed: int = 0,
) -> dict[str, float]:
    a = json.loads(path_a.read_text(encoding="utf-8"))
    b = json.loads(path_b.read_text(encoding="utf-8"))
    ba = {r["id"]: r for r in a["blocks"]}
    bb = {r["id"]: r for r in b["blocks"]}
    common = sorted(set(ba) & set(bb))
    if not common:
        raise ValueError("No common block ids between the two score files.")

    # Cluster by work so correlated blocks within a work resample together
    by_work: dict[str, list[float]] = {}
    diffs_all: list[float] = []
    for rid in common:
        d = float(bb[rid][metric]) - float(ba[rid][metric])
        by_work.setdefault(ba[rid]["work"], []).append(d)
        diffs_all.append(d)

    works = sorted(by_work)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sampled = rng.choice(len(works), size=len(works), replace=True)
        vals = [v for idx in sampled for v in by_work[works[idx]]]
        boot_means[i] = float(np.mean(vals))

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_blocks": len(common),
        "n_works": len(works),
        "mean_diff": float(np.mean(diffs_all)),
        "median_diff": float(np.median(diffs_all)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "b_better": sum(d > 0 for d in diffs_all),
        "a_better": sum(d < 0 for d in diffs_all),
    }


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python bench/paired.py <a.score.json> <b.score.json> [metric]")
        sys.exit(2)
    pa, pb = Path(sys.argv[1]), Path(sys.argv[2])
    metric = sys.argv[3] if len(sys.argv) > 3 else "chrf_plain"
    res = paired_bootstrap(pa, pb, metric=metric)
    sig = "SIGNIFICANT" if (res["ci_lo"] > 0 or res["ci_hi"] < 0) else "inside noise"
    print(
        f"{pb.stem} - {pa.stem} [{metric}] ({res['n_blocks']} blocks / {res['n_works']} works): "
        f"mean={res['mean_diff']:+.2f} (95% CI [{res['ci_lo']:+.2f}, {res['ci_hi']:+.2f}], {sig}) | "
        f"median={res['median_diff']:+.2f} | B better {res['b_better']}, A better {res['a_better']}"
    )


if __name__ == "__main__":
    main()
