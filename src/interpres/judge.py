"""Layer 3 evaluation: GEMBA-MQM scholastic rubric & blind A/B packet builder.

Follows WMT24-26 GEMBA-MQM / ESA best practices adapted for scholastic philosophy:
- Structured error-span annotation (never vague 1-10 Likert ratings).
- Explicit scholastic error categories (Terminology/Philosophical, Logical Reversal,
  Mistranslation, Omission, Addition, Fluency, Formatting/Citations).
- Blind randomized A/B packets with a persisted key so human reviewers or frontier
  judges (Claude Sonnet / Gemini Pro, always cross-family) never see model identities.

This module makes ZERO paid API calls on its own; it generates deterministic judge
prompts and scores parsed JSON responses.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

SEVERITY_WEIGHTS = {"minor": 1, "major": 5, "critical": 25}

MQM_SYSTEM_PROMPT = """You are an expert evaluator of Latin-to-English translations of medieval and early-modern scholastic philosophy and theology (Aquinas, Scotus, Cajetan, Soto, Suárez, Poinsot, Salmanticenses).

Evaluate the candidate English translation strictly against the Latin source using Multidimensional Quality Metrics (MQM). Identify EVERY distinct error span and classify it:

Categories:
- accuracy.mistranslation: wrong meaning of a phrase, clause, or syntactic relation
- accuracy.logical_reversal: drops/inverts a negation, quantifier, or syllogistic step (e.g. quia/quamvis, non/omnis, antecedens/consequens)
- accuracy.omission: source content dropped
- accuracy.addition: invented content not in the Latin
- terminology.philosophical: imprecise or anachronistic rendering of technical scholastic terms (e.g. esse vs ens, ratio, habitus, species, potentia, suppositum, formaliter/virtualiter, simpliciter/secundum quid)
- fluency.grammar: ungrammatical, broken, or unreadable English
- formatting.structure: broken Markdown, missing/renumbered ^[footnotes], altered printed citation numerals, untranslated Latin quotation, or unwanted bracketed Latin glosses [*...*]

Severities:
- minor (-1): awkward phrasing or tiny nuance loss; argument remains accurate
- major (-5): clear mistranslation, dropped clause, or serious terminology blur
- critical (-25): reverses the philosophical/theological argument, drops a negation, hallucinates a claim, or leaves a sentence untranslated

Return ONLY valid JSON:
{
  "errors": [
    {"span": "...", "category": "...", "severity": "minor|major|critical", "reason": "..."}
  ],
  "overall_note": "1-2 sentence summary"
}
If the translation has no errors, return {"errors": [], "overall_note": "Clean."}.
"""


def mqm_penalty(errors: list[dict[str, Any]]) -> int:
    return sum(SEVERITY_WEIGHTS.get(str(e.get("severity", "")).lower(), 0) for e in errors)


def make_mqm_prompt(ref_rec: dict[str, Any], pred_text: str, *, include_reference: bool = False) -> list[dict[str, str]]:
    parts = [
        f"Work: {ref_rec['author']}, {ref_rec['title']} (mode: {ref_rec['mode']})",
        f"[Latin source]\n{ref_rec['la']}",
    ]
    if include_reference:
        parts.append(f"[Reference translation (for orientation only; other valid renderings are fine)]\n{ref_rec['en']}")
    parts.append(f"[Candidate translation to evaluate]\n{pred_text.strip()}")
    return [
        {"role": "system", "content": MQM_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def build_blind_ab_packet(
    ref_jsonl: Path,
    preds_a: Path,
    preds_b: Path,
    out_dir: Path,
    *,
    label_a: str,
    label_b: str,
    limit: int = 40,
    seed: int = 42,
) -> Path:
    """Create a randomized blind A/B evaluation packet (for human or cross-family LLM judging)."""
    refs = [json.loads(ln) for ln in ref_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pa = {json.loads(ln)["id"]: json.loads(ln)["prediction"] for ln in preds_a.read_text(encoding="utf-8").splitlines() if ln.strip()}
    pb = {json.loads(ln)["id"]: json.loads(ln)["prediction"] for ln in preds_b.read_text(encoding="utf-8").splitlines() if ln.strip()}

    rng = random.Random(seed)
    chosen = list(refs)
    rng.shuffle(chosen)
    chosen = chosen[:limit]

    out_dir.mkdir(parents=True, exist_ok=True)
    packet_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    md_lines = [f"# Blind A/B Translation Packet ({len(chosen)} passages)\n"]

    for idx, r in enumerate(chosen, 1):
        rid = r["id"]
        flip = rng.random() < 0.5
        cand_1 = pb[rid] if flip else pa[rid]
        cand_2 = pa[rid] if flip else pb[rid]
        key_rows.append(
            {
                "item": idx,
                "id": rid,
                "candidate_1": label_b if flip else label_a,
                "candidate_2": label_a if flip else label_b,
            }
        )
        packet_rows.append(
            {
                "item": idx,
                "id": rid,
                "work": r["work"],
                "author": r["author"],
                "mode": r["mode"],
                "la": r["la"],
                "candidate_1": cand_1,
                "candidate_2": cand_2,
            }
        )
        md_lines.extend(
            [
                f"## Item {idx} — {r['author']} ({r['work']}, `{r['mode']}`)\n",
                f"**Latin:**\n> {r['la']}\n",
                f"**Candidate 1:**\n{cand_1}\n",
                f"**Candidate 2:**\n{cand_2}\n",
                "---\n",
            ]
        )

    packet_path = out_dir / "packet.jsonl"
    with packet_path.open("w", encoding="utf-8") as f:
        for row in packet_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "packet.md").write_text("\n".join(md_lines), encoding="utf-8")
    (out_dir / "key.json").write_text(json.dumps(key_rows, indent=2), encoding="utf-8")
    return packet_path
