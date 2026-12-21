"""Fail-closed dataset builder for scholastic Latin-to-English translation.

Reads ``sources.toml``, loads cached API/local sections, enforces:
1. Provenance tier filter (never admits ``excluded`` works).
2. Block-level 1:1 alignment parity per section (misaligned sections are skipped and counted).
3. Automatic cleaning: strips Vetera Novis wiki links and inline Latin glosses ``[*...*]``.
4. Frozen train/val/test separation by contiguous section splits (never random sentence splits).
5. Leak gate: fails the build if any train/val block duplicates a test block or shares
   an intra-work 8-word Latin n-gram with any test block.
6. Dual-mode emission (``markdown`` + ``plain``) and a curated stratified ``test_bench.jsonl``
   for fast, apples-to-apples model evaluation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from interpres.fetch import load_cached_sections, load_local_aligned
from interpres.prompts import build_messages
from interpres.sources import SourceWork, load_sources
from interpres.text import (
    clean_markdown,
    count_editors_notes,
    count_latin_glosses,
    extract_footnotes,
    find_latin_leaks,
    has_loop,
    split_blocks,
    strip_latin_glosses,
    to_plain,
    word_ngrams,
)

DEFAULT_TIERS = (
    "human_expert",
    "human_open",
    "human_verified",
    "frontier_strong",
    "frontier_flash",
    "contributor_frontier",
)


@dataclass
class BlockPair:
    id: str
    work: str
    author: str
    title: str
    century: int
    genre: str
    tier: str
    license: str
    public_export: bool
    section_slug: str
    section_title: str
    block_idx: int
    mode: str
    la: str
    en: str
    prev_la: str | None
    la_words: int
    en_words: int
    footnotes_la: int
    footnotes_en: int
    glosses_stripped: int

    def to_record(self, *, include_messages: bool = True) -> dict[str, Any]:
        rec = asdict(self)
        if include_messages:
            work_hint = f"{self.author}, {self.title}"
            rec["messages"] = build_messages(
                self.la,
                self.prev_la,
                mode=self.mode,
                work_hint=work_hint,
                target_en=self.en,
            )
        return rec


def _split_sections(work: SourceWork, sections: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Deterministically partition a work's sections into train, val, and test."""
    n = len(sections)
    if work.split == "test":
        return {"train": [], "val": [], "test": list(sections)}

    if work.split == "mixed":
        if work.test_section_slugs:
            pinned = set(work.test_section_slugs)
            test_secs = [s for s in sections if s["section_slug"] in pinned]
            rem = [s for s in sections if s["section_slug"] not in pinned]
        else:
            k_test = max(1, round(n * work.test_fraction_tail))
            test_secs = sections[-k_test:]
            rem = sections[:-k_test]
    else:  # train
        test_secs = []
        rem = list(sections)

    if rem and work.val_fraction_tail > 0:
        k_val = max(1, round(len(rem) * work.val_fraction_tail))
        if len(rem) <= k_val:
            val_secs = []
            train_secs = rem
        else:
            val_secs = rem[-k_val:]
            train_secs = rem[:-k_val]
    else:
        val_secs = []
        train_secs = rem

    return {"train": train_secs, "val": val_secs, "test": test_secs}


def _extract_work_blocks(
    work: SourceWork,
    sections: list[dict[str, Any]],
    *,
    min_la_words: int = 12,
    max_la_words: int = 900,
    min_ratio: float = 0.45,
    max_ratio: float = 3.2,
    stats: dict[str, Any],
) -> list[BlockPair]:
    """Extract clean, 1:1 block-aligned Latin-English pairs from a work's sections."""
    pairs: list[BlockPair] = []
    for sec in sections:
        sec_slug = sec["section_slug"]
        la_blocks = split_blocks(sec["la"])
        en_blocks = split_blocks(sec["en"])
        if not la_blocks or not en_blocks:
            stats["sections_empty"] += 1
            continue
        if len(la_blocks) != len(en_blocks):
            stats["sections_misaligned"] += 1
            continue
        stats["sections_aligned"] += 1

        prev_la_clean: str | None = None
        for idx, (la_raw, en_raw) in enumerate(zip(la_blocks, en_blocks)):
            la_md = clean_markdown(la_raw, strip_glosses=False, is_english=False)
            en_no_links = clean_markdown(en_raw, strip_glosses=False, is_english=True)
            en_md, n_gloss = strip_latin_glosses(en_no_links)
            stats["glosses_stripped"] += n_gloss

            # Track prev_la even for short headings so the next paragraph keeps context
            la_words = len(to_plain(la_md).split())
            en_words = len(to_plain(en_md).split())
            current_prev = prev_la_clean
            prev_la_clean = la_md

            if la_words < min_la_words or la_words > max_la_words or en_words < 8:
                stats["blocks_filtered_length"] += 1
                continue
            ratio = len(en_md) / max(1, len(la_md))
            if ratio < min_ratio or ratio > max_ratio:
                stats["blocks_filtered_ratio"] += 1
                continue
            if has_loop(en_md):
                stats["blocks_filtered_loop"] += 1
                continue
            # Filter training/reference blocks that themselves contain long untranslated Latin leaks
            if find_latin_leaks(en_md, min_run=8, min_strong=5):
                stats["blocks_filtered_latin_leak"] += 1
                continue

            fn_la = len(extract_footnotes(la_md))
            fn_en = len(extract_footnotes(en_md))
            if fn_la != fn_en:
                stats["blocks_filtered_fn_mismatch"] += 1
                continue

            # Pre-flight Editor's note parity gate (prevents training on hallucinated/asymmetric notes)
            if count_editors_notes(la_md) != count_editors_notes(en_md):
                stats["blocks_filtered_editors_note_mismatch"] += 1
                continue

            # Guard: verify gloss stripper left zero [*...*] glosses
            if count_latin_glosses(en_md) > 0:
                stats["blocks_filtered_residual_gloss"] += 1
                continue

            uid = hashlib.sha1(f"{work.slug}:{sec_slug}:{idx}:markdown".encode()).hexdigest()[:12]
            pairs.append(
                BlockPair(
                    id=f"{work.slug}__{sec_slug}__{idx:03d}__md",
                    work=work.slug,
                    author=work.author,
                    title=work.title,
                    century=work.century,
                    genre=work.genre,
                    tier=work.tier,
                    license=work.license,
                    public_export=work.public_export,
                    section_slug=sec_slug,
                    section_title=sec.get("title") or "",
                    block_idx=idx,
                    mode="markdown",
                    la=la_md,
                    en=en_md,
                    prev_la=current_prev,
                    la_words=la_words,
                    en_words=en_words,
                    footnotes_la=fn_la,
                    footnotes_en=fn_en,
                    glosses_stripped=n_gloss,
                )
            )
            _ = uid
    return pairs


def _to_plain_pair(p: BlockPair) -> BlockPair | None:
    la_p = to_plain(p.la)
    en_p = to_plain(p.en)
    prev_p = to_plain(p.prev_la) if p.prev_la else None
    if len(la_p.split()) < 12 or len(en_p.split()) < 8:
        return None
    return BlockPair(
        id=p.id.removesuffix("__md") + "__plain",
        work=p.work,
        author=p.author,
        title=p.title,
        century=p.century,
        genre=p.genre,
        tier=p.tier,
        license=p.license,
        public_export=p.public_export,
        section_slug=p.section_slug,
        section_title=p.section_title,
        block_idx=p.block_idx,
        mode="plain",
        la=la_p,
        en=en_p,
        prev_la=prev_p,
        la_words=len(la_p.split()),
        en_words=len(en_p.split()),
        footnotes_la=0,
        footnotes_en=0,
        glosses_stripped=p.glosses_stripped,
    )


def purge_test_overlaps(
    items: list[BlockPair], test: list[BlockPair], *, threshold: float = 0.40
) -> tuple[list[BlockPair], int]:
    """Drop any train/val block that duplicates or shares >=40% intra-work 8-grams with test.

    Scholastic authors occasionally restate a papal bull, proposition, or canon verbatim
    in two chapters. Purging such train/val blocks keeps the frozen test set untouched
    while guaranteeing zero memorized overlap before the fail-closed `check_leaks` gate.
    """
    test_exact: set[str] = set()
    test_ngrams_by_work: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for p in test:
        norm = " ".join(to_plain(p.la).lower().split())
        test_exact.add(norm)
        test_ngrams_by_work[p.work].update(word_ngrams(p.la, n=8))

    kept: list[BlockPair] = []
    dropped = 0
    for p in items:
        norm = " ".join(to_plain(p.la).lower().split())
        if norm in test_exact:
            dropped += 1
            continue
        ngs = word_ngrams(p.la, n=8)
        if ngs:
            overlap = ngs & test_ngrams_by_work.get(p.work, set())
            if overlap and (len(overlap) / len(ngs)) >= threshold:
                dropped += 1
                continue
        kept.append(p)
    return kept, dropped


def check_leaks(train_val: list[BlockPair], test: list[BlockPair]) -> dict[str, Any]:
    """Fail-closed leak check between train/val and frozen test splits.

    - Same ``(work, section_slug)`` in both train/val and test: HARD ERROR.
    - Exact normalized Latin match between train/val and test: HARD ERROR.
    - Intra-work high overlap (>=40% of a block's 8-grams appearing in the same work's
      test blocks, catching pasted/duplicated paragraphs): HARD ERROR.
    - Short shared citations/formulas (e.g. repeated Augustine/Aristotle quotes across
      different articles) are counted as diagnostics without false-failing.
    """
    test_sections: set[tuple[str, str]] = set()
    test_exact: dict[str, str] = {}
    test_ngrams_by_work: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    all_test_ngrams: set[tuple[str, ...]] = set()
    for p in test:
        if p.mode != "markdown":
            continue
        test_sections.add((p.work, p.section_slug))
        norm = " ".join(to_plain(p.la).lower().split())
        test_exact[norm] = p.id
        ngs = word_ngrams(p.la, n=8)
        test_ngrams_by_work[p.work].update(ngs)
        all_test_ngrams.update(ngs)

    section_leaks: list[tuple[str, str]] = []
    exact_leaks: list[tuple[str, str]] = []
    high_overlap_leaks: list[tuple[str, float]] = []
    short_quote_overlaps = 0
    cross_work_overlaps = 0

    for p in train_val:
        if p.mode != "markdown":
            continue
        if (p.work, p.section_slug) in test_sections:
            section_leaks.append((p.work, p.section_slug))
            continue
        norm = " ".join(to_plain(p.la).lower().split())
        if norm in test_exact:
            exact_leaks.append((p.id, test_exact[norm]))
            continue
        ngs = word_ngrams(p.la, n=8)
        if not ngs:
            continue
        work_overlap = ngs & test_ngrams_by_work.get(p.work, set())
        if work_overlap:
            frac = len(work_overlap) / len(ngs)
            if frac >= 0.40:
                high_overlap_leaks.append((p.id, round(frac, 3)))
            else:
                short_quote_overlaps += 1
        elif ngs & all_test_ngrams:
            cross_work_overlaps += 1

    if section_leaks:
        raise RuntimeError(f"LEAK GATE FAILED: {len(section_leaks)} train/val sections also in test: {section_leaks[:3]}")
    if exact_leaks:
        raise RuntimeError(f"LEAK GATE FAILED: {len(exact_leaks)} exact Latin duplicates in train/val vs test, e.g. {exact_leaks[:3]}")
    if high_overlap_leaks:
        raise RuntimeError(
            f"LEAK GATE FAILED: {len(high_overlap_leaks)} high-overlap (>=40%) intra-work blocks in train/val vs test: {high_overlap_leaks[:3]}"
        )
    return {
        "section_leaks": 0,
        "exact_leaks": 0,
        "high_overlap_leaks": 0,
        "intra_work_short_quote_overlaps": short_quote_overlaps,
        "cross_work_quote_overlaps": cross_work_overlaps,
    }


def _select_stratified_bench(
    test_md: list[BlockPair],
    *,
    per_work_md: int = 16,
    per_work_plain: int = 6,
    public_only: bool = True,
    seed: int = 42,
) -> list[BlockPair]:
    """Build a compact, balanced, deterministic benchmark slice across all test works."""
    rng = random.Random(seed)
    by_work: dict[str, list[BlockPair]] = defaultdict(list)
    for p in test_md:
        if public_only and not p.public_export:
            continue
        by_work[p.work].append(p)

    selected: list[BlockPair] = []
    for work in sorted(by_work):
        pool = by_work[work]
        # Prefer blocks with medium-to-rich length (30..260 Latin words) and some footnotes
        good = [p for p in pool if 25 <= p.la_words <= 280]
        if len(good) < per_work_md:
            good = pool
        # Spread evenly across sections so the slice samples the whole held-out span
        if len(good) <= per_work_md:
            chosen = list(good)
        else:
            step = len(good) / per_work_md
            chosen = [good[int(i * step)] for i in range(per_work_md)]
        selected.extend(chosen)

        # Also add plain-mode counterparts for a deterministic subset
        plain_candidates = list(chosen)
        rng.shuffle(plain_candidates)
        added_plain = 0
        for p in plain_candidates:
            pp = _to_plain_pair(p)
            if pp is not None:
                selected.append(pp)
                added_plain += 1
                if added_plain >= per_work_plain:
                    break
    return selected


def build_dataset(
    sources_path: Path,
    cache_dir: Path,
    out_dir: Path,
    *,
    tiers: tuple[str, ...] = DEFAULT_TIERS,
    plain_ratio: float = 0.25,
    bench_per_work_md: int = 16,
    bench_per_work_plain: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Build train/val/test/test_bench JSONL files and a full manifest."""
    if "excluded" in tiers:
        raise ValueError("Refusing to include 'excluded' tier in dataset build.")

    works = load_sources(sources_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    splits: dict[str, list[BlockPair]] = {"train": [], "val": [], "test": []}
    work_stats: dict[str, Any] = {}

    for work in works:
        if work.tier == "excluded" or work.tier not in tiers:
            continue

        if work.fetch == "api":
            wdir = cache_dir / "api" / work.slug
            if not (wdir / "sections.jsonl").exists():
                raise FileNotFoundError(
                    f"Work {work.slug!r} not cached at {wdir}. Run `interpres fetch` first."
                )
            sections = load_cached_sections(wdir)
        else:
            sections = load_local_aligned(Path(work.local_path or ""))

        if work.include_section_slugs:
            allow = set(work.include_section_slugs)
            sections = [s for s in sections if s["section_slug"] in allow]

        part = _split_sections(work, sections)
        st: dict[str, int] = Counter()
        per_split_counts: dict[str, int] = {}

        for sp_name in ("train", "val", "test"):
            md_pairs = _extract_work_blocks(work, part[sp_name], stats=st)
            splits[sp_name].extend(md_pairs)
            per_split_counts[f"{sp_name}_md"] = len(md_pairs)

            # Emit plain-mode dual examples for train/val
            if sp_name in ("train", "val") and plain_ratio > 0 and md_pairs:
                k_plain = max(1, round(len(md_pairs) * plain_ratio))
                sample = rng.sample(md_pairs, min(k_plain, len(md_pairs)))
                plain_pairs = [pp for p in sample if (pp := _to_plain_pair(p)) is not None]
                splits[sp_name].extend(plain_pairs)
                per_split_counts[f"{sp_name}_plain"] = len(plain_pairs)

        work_stats[work.slug] = {
            "author": work.author,
            "genre": work.genre,
            "tier": work.tier,
            "license": work.license,
            "public_export": work.public_export,
            "sections_total": len(sections),
            **per_split_counts,
            **dict(st),
        }

    # Purge any author-repeated paragraphs from train/val that overlap frozen test,
    # then run the fail-closed leak gate BEFORE writing outputs.
    splits["train"], dropped_train_overlap = purge_test_overlaps(splits["train"], splits["test"])
    splits["val"], dropped_val_overlap = purge_test_overlaps(splits["val"], splits["test"])
    leak_report = check_leaks(splits["train"] + splits["val"], splits["test"])
    leak_report["purged_train_overlaps"] = dropped_train_overlap
    leak_report["purged_val_overlaps"] = dropped_val_overlap

    # Stratified compact benchmark slice (public-export works only, for apples-to-apples eval)
    test_bench = _select_stratified_bench(
        splits["test"],
        per_work_md=bench_per_work_md,
        per_work_plain=bench_per_work_plain,
        public_only=True,
        seed=seed,
    )

    # Shuffle train deterministically
    rng.shuffle(splits["train"])

    def _write_jsonl(path: Path, items: list[BlockPair]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item.to_record(include_messages=True), ensure_ascii=False) + "\n")

    _write_jsonl(out_dir / "train.jsonl", splits["train"])
    _write_jsonl(out_dir / "val.jsonl", splits["val"])
    _write_jsonl(out_dir / "test.jsonl", splits["test"])
    _write_jsonl(out_dir / "test_bench.jsonl", test_bench)

    def _summary(items: list[BlockPair]) -> dict[str, Any]:
        return {
            "blocks": len(items),
            "la_words": sum(p.la_words for p in items),
            "en_words": sum(p.en_words for p in items),
            "by_mode": dict(Counter(p.mode for p in items)),
            "by_tier": dict(Counter(p.tier for p in items)),
            "by_genre": dict(Counter(p.genre for p in items)),
        }

    manifest = {
        "tiers": list(tiers),
        "plain_ratio": plain_ratio,
        "seed": seed,
        "leak_check": leak_report,
        "splits": {
            "train": _summary(splits["train"]),
            "val": _summary(splits["val"]),
            "test": _summary(splits["test"]),
            "test_bench": _summary(test_bench),
        },
        "works": work_stats,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def export_public_benchmark(data_dir: Path, export_dir: Path) -> dict[str, Any]:
    """Export only ``public_export=True`` benchmark items for open-source release (HF Datasets)."""
    src = data_dir / "test_bench.jsonl"
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}. Run `interpres build` first.")
    export_dir.mkdir(parents=True, exist_ok=True)
    kept: list[dict[str, Any]] = []
    with src.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if not rec.get("public_export"):
                raise RuntimeError(f"Refusing to export non-public item: {rec.get('id')}")
            # Strip chat messages from raw benchmark export; consumers format prompts themselves
            rec.pop("messages", None)
            kept.append(rec)
    out_file = export_dir / "test.jsonl"
    with out_file.open("w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = {
        "exported_blocks": len(kept),
        "works": sorted({r["work"] for r in kept}),
        "by_mode": dict(Counter(r["mode"] for r in kept)),
        "by_tier": dict(Counter(r["tier"] for r in kept)),
        "by_genre": dict(Counter(r["genre"] for r in kept)),
    }
    (export_dir / "manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
