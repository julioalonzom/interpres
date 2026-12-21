"""Declarative source registry loader and provenance guard.

Follows the fail-closed discipline of lector:
- Every work must declare an explicit provenance tier and license.
- Works marked ``excluded`` can never enter train/val/test.
- Works with ``public_export = false`` (e.g. contributor website-only translations)
  can never be included in a public Hugging Face dataset export.
- Test sections/works are frozen in ``sources.toml`` before any training run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomllib

VALID_TIERS = (
    "human_expert",          # Original translation by a domain-expert human scholar/friar (e.g. spiritual_hedgehog)
    "human_open",            # Open-license human scholarly translations (e.g. Peter Simpson)
    "human_verified",        # AI-drafted translation corrected & verified by a domain-expert human (e.g. spiritual_hedgehog)
    "contributor_frontier",  # Contributor-curated Opus/Sonnet translations (website-only permission)
    "frontier_strong",       # CC0/CC-BY Vetera Novis works by Claude Sonnet / GPT-6.1 Sol + ROOT
    "frontier_flash",        # CC0/CC-BY Vetera Novis works by Gemini 3.8 Flash (+ Sonnet/QA)
    "excluded",              # Explicitly barred (Haiku/DeepSeek drafts, archaic PD like Benziger, etc.)
)

VALID_SPLITS = ("train", "test", "mixed")


@dataclass(frozen=True)
class SourceWork:
    slug: str
    title: str
    author: str
    century: int
    genre: str
    tier: str
    translator: str
    license: str
    public_export: bool
    split: str
    fetch: str = "api"                 # "api" | "local"
    local_path: str | None = None
    test_fraction_tail: float = 0.0    # For split="mixed": deterministic tail holdout fraction
    test_section_slugs: tuple[str, ...] = field(default_factory=tuple)
    include_section_slugs: tuple[str, ...] = field(default_factory=tuple)  # Optional whitelist of specific sections
    val_fraction_tail: float = 0.03    # Tail of non-test sections reserved for val
    notes: str = ""

    def validate(self) -> None:
        if self.tier not in VALID_TIERS:
            raise ValueError(f"{self.slug}: invalid tier {self.tier!r}")
        if self.split not in VALID_SPLITS:
            raise ValueError(f"{self.slug}: invalid split {self.split!r}")
        if self.split == "mixed" and not (self.test_section_slugs or self.test_fraction_tail > 0):
            raise ValueError(f"{self.slug}: split='mixed' requires test_section_slugs or test_fraction_tail > 0")
        if self.fetch == "local" and not self.local_path:
            raise ValueError(f"{self.slug}: fetch='local' requires local_path")
        if self.tier == "contributor_frontier" and self.public_export:
            raise ValueError(
                f"{self.slug}: contributor_frontier works with website-only permission must have public_export=false"
            )


def load_sources(path: Path) -> list[SourceWork]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    works: list[SourceWork] = []
    seen: set[str] = set()
    for entry in data.get("works") or []:
        w = SourceWork(
            slug=entry["slug"],
            title=entry["title"],
            author=entry["author"],
            century=int(entry["century"]),
            genre=entry["genre"],
            tier=entry["tier"],
            translator=entry["translator"],
            license=entry["license"],
            public_export=bool(entry.get("public_export", False)),
            split=entry["split"],
            fetch=entry.get("fetch", "api"),
            local_path=entry.get("local_path"),
            test_fraction_tail=float(entry.get("test_fraction_tail", 0.0)),
            test_section_slugs=tuple(entry.get("test_section_slugs") or ()),
            include_section_slugs=tuple(entry.get("include_section_slugs") or ()),
            val_fraction_tail=float(entry.get("val_fraction_tail", 0.03)),
            notes=entry.get("notes", ""),
        )
        w.validate()
        if w.slug in seen:
            raise ValueError(f"Duplicate work slug in {path}: {w.slug}")
        seen.add(w.slug)
        works.append(w)
    return works
