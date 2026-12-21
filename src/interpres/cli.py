"""Command-line interface for interpres."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from interpres.dataset import DEFAULT_TIERS, build_dataset, export_public_benchmark
from interpres.fetch import fetch_api_work
from interpres.judge import build_blind_ab_packet
from interpres.score import format_report, score_predictions
from interpres.sources import load_sources


def _cmd_fetch(args: argparse.Namespace) -> int:
    works = load_sources(Path(args.sources))
    tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
    cache_dir = Path(args.cache)
    slugs = set(args.work) if args.work else None
    for w in works:
        if w.tier == "excluded" or w.tier not in tiers:
            continue
        if slugs and w.slug not in slugs:
            continue
        if w.fetch != "api":
            print(f"[skip] {w.slug} (fetch={w.fetch})")
            continue
        print(f"[fetch] {w.slug} ({w.tier}, {w.split}) ...", flush=True)
        wdir = fetch_api_work(w.slug, cache_dir, force=args.force)
        n_lines = sum(1 for _ in (wdir / "sections.jsonl").open(encoding="utf-8"))
        print(f"        -> {n_lines} parallel sections cached at {wdir}")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
    manifest = build_dataset(
        Path(args.sources),
        Path(args.cache),
        Path(args.out),
        tiers=tiers,
        plain_ratio=args.plain_ratio,
        bench_per_work_md=args.bench_md,
        bench_per_work_plain=args.bench_plain,
        seed=args.seed,
    )
    print(json.dumps(manifest["splits"], indent=2))
    print("Leak check:", manifest["leak_check"])
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    res = score_predictions(Path(args.ref), Path(args.pred))
    print(format_report(res, name=args.name or Path(args.pred).stem))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _cmd_export_bench(args: argparse.Namespace) -> int:
    summary = export_public_benchmark(Path(args.data), Path(args.out))
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_blind_packet(args: argparse.Namespace) -> int:
    p = build_blind_ab_packet(
        Path(args.ref),
        Path(args.a),
        Path(args.b),
        Path(args.out),
        label_a=args.label_a or Path(args.a).stem,
        label_b=args.label_b or Path(args.b).stem,
        limit=args.limit,
        seed=args.seed,
    )
    print(f"Wrote blind A/B packet to {p.parent}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="interpres", description="Scholastic Latin->English MT toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch", help="Fetch and cache works declared in sources.toml")
    p_fetch.add_argument("--sources", default="sources.toml")
    p_fetch.add_argument("--cache", default="cache")
    p_fetch.add_argument("--tiers", default=",".join(DEFAULT_TIERS))
    p_fetch.add_argument("--work", action="append", help="Specific work slug(s) to fetch")
    p_fetch.add_argument("--force", action="store_true")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_build = sub.add_parser("build", help="Build leak-checked train/val/test/test_bench JSONLs")
    p_build.add_argument("--sources", default="sources.toml")
    p_build.add_argument("--cache", default="cache")
    p_build.add_argument("--out", default="data")
    p_build.add_argument("--tiers", default=",".join(DEFAULT_TIERS))
    p_build.add_argument("--plain-ratio", type=float, default=0.25)
    p_build.add_argument("--bench-md", type=int, default=16)
    p_build.add_argument("--bench-plain", type=int, default=6)
    p_build.add_argument("--seed", type=int, default=42)
    p_build.set_defaults(func=_cmd_build)

    p_score = sub.add_parser("score", help="Score predictions JSONL against reference JSONL")
    p_score.add_argument("ref", help="Reference JSONL (e.g. data/test_bench.jsonl)")
    p_score.add_argument("pred", help="Predictions JSONL")
    p_score.add_argument("--name", default="")
    p_score.add_argument("--json", help="Write detailed JSON report here")
    p_score.set_defaults(func=_cmd_score)

    p_exp = sub.add_parser("export-bench", help="Export public-safe benchmark split for HF release")
    p_exp.add_argument("--data", default="data")
    p_exp.add_argument("--out", default="cache/interpres-bench-v0")
    p_exp.set_defaults(func=_cmd_export_bench)

    p_ab = sub.add_parser("blind-ab", help="Generate randomized blind A/B packet from two runs")
    p_ab.add_argument("ref")
    p_ab.add_argument("a")
    p_ab.add_argument("b")
    p_ab.add_argument("--out", required=True)
    p_ab.add_argument("--label-a", default="")
    p_ab.add_argument("--label-b", default="")
    p_ab.add_argument("--limit", type=int, default=40)
    p_ab.add_argument("--seed", type=int, default=42)
    p_ab.set_defaults(func=_cmd_blind_packet)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
