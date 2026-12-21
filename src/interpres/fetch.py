"""Fetch and cache parallel Latin-English works from Vetera Novis API or local files.

Works are cached under ``cache/api/<slug>/`` as:
- ``outline.json``: full work metadata, section tree, and ``source_groups`` provenance
- ``sections.jsonl``: one JSON object per aligned section with ``id``, ``slug``,
  ``title``, ``la``, ``en``, and ``path`` (breadcrumb in the outline)

Using ``curl`` as primary transport with ``urllib`` fallback avoids macOS Python
certificate-store issues while remaining dependency-free.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

API_BASE = "https://api.scholathomistica.com/api"


def _get_json(url: str, timeout: int = 45) -> Any:
    if shutil.which("curl"):
        res = subprocess.run(
            ["curl", "-sS", "--fail", "--max-time", str(timeout), url],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout)
        raise RuntimeError(f"curl failed ({res.returncode}) for {url}: {res.stderr.strip()}")
    req = urllib.request.Request(url, headers={"User-Agent": "interpres/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _flatten_outline(
    nodes: list[dict[str, Any]],
    prefix: list[str] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    prefix = prefix or []
    for node in nodes:
        title = (node.get("title") or "").strip()
        path = [*prefix, title] if title else list(prefix)
        out.append(
            {
                "id": node["id"],
                "slug": node.get("slug") or f"sec-{node['id']}",
                "title": title,
                "section_type": node.get("section_type") or "",
                "path": " > ".join(path),
                "text_bytes": node.get("text_bytes") or {},
            }
        )
        children = node.get("children") or []
        if children:
            out.extend(_flatten_outline(children, path))
    return out


def fetch_api_work(
    slug: str,
    cache_dir: Path,
    *,
    force: bool = False,
    batch_size: int = 25,
    sleep_s: float = 0.05,
) -> Path:
    """Fetch a work's outline and all parallel Latin/English sections from Vetera Novis API.

    Always pulls the default main ``la`` and ``en`` streams (never named alternative
    editions such as ``en:dominican-fathers``).
    """
    work_dir = cache_dir / "api" / slug
    sections_path = work_dir / "sections.jsonl"
    outline_path = work_dir / "outline.json"
    if sections_path.exists() and outline_path.exists() and not force:
        return work_dir

    work_dir.mkdir(parents=True, exist_ok=True)
    outline = _get_json(f"{API_BASE}/works/{slug}/outline")
    outline_path.write_text(json.dumps(outline, ensure_ascii=False, indent=2), encoding="utf-8")

    flat = _flatten_outline(outline.get("sections") or [])
    # Keep sections that likely have text (or check all if text_bytes is empty/missing)
    sec_by_id = {s["id"]: s for s in flat}
    all_ids = [s["id"] for s in flat]

    rows: list[dict[str, Any]] = []
    for start in range(0, len(all_ids), batch_size):
        chunk = all_ids[start : start + batch_size]
        qs = "&".join(f"section_ids={sid}" for sid in chunk)
        url = f"{API_BASE}/works/{slug}/sections/texts?{qs}&lang=la&lang=en"
        payload = _get_json(url)
        for sec in payload.get("sections") or []:
            texts = sec.get("texts") or {}
            la_obj = texts.get("la")
            en_obj = texts.get("en")
            if not (la_obj and en_obj):
                continue
            la_text = (la_obj.get("content") or "").strip()
            en_text = (en_obj.get("content") or "").strip()
            if not (la_text and en_text):
                continue
            meta = sec_by_id.get(sec["id"], {})
            rows.append(
                {
                    "section_id": sec["id"],
                    "section_slug": meta.get("slug") or f"sec-{sec['id']}",
                    "title": meta.get("title") or "",
                    "path": meta.get("path") or "",
                    "la_text_id": la_obj.get("id"),
                    "en_text_id": en_obj.get("id"),
                    "la": la_text,
                    "en": en_text,
                }
            )
        if sleep_s > 0:
            time.sleep(sleep_s)

    with sections_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return work_dir


def load_cached_sections(work_dir: Path) -> list[dict[str, Any]]:
    """Load cached sections from ``sections.jsonl``."""
    p = work_dir / "sections.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"Missing cached sections: {p}")
    rows: list[dict[str, Any]] = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_local_aligned(path: Path) -> list[dict[str, Any]]:
    """Load a local JSONL file of pre-aligned sections/pairs (for future custom imports).

    Each line must have ``section_slug``, ``la``, and ``en`` (optional ``title``, ``path``).
    """
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "la" not in obj or "en" not in obj:
                raise ValueError(f"{path}:{idx} missing required 'la'/'en' keys")
            obj.setdefault("section_slug", f"local-{idx:05d}")
            obj.setdefault("title", "")
            obj.setdefault("path", "")
            rows.append(obj)
    return rows
