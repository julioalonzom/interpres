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
    stratified: bool = True,
) -> Path:
    """Create a randomized blind A/B evaluation packet (for human or cross-family LLM judging).

    When `stratified=True`, selects distinct Latin passages evenly across all works
    (preferring `markdown` mode so duplicate plain/markdown pairs aren't double-judged).
    """
    refs = [json.loads(ln) for ln in ref_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pa = {json.loads(ln)["id"]: json.loads(ln)["prediction"] for ln in preds_a.read_text(encoding="utf-8").splitlines() if ln.strip()}
    pb = {json.loads(ln)["id"]: json.loads(ln)["prediction"] for ln in preds_b.read_text(encoding="utf-8").splitlines() if ln.strip()}

    rng = random.Random(seed)
    if stratified:
        # Prefer markdown rows (avoid judging identical Latin twice in plain & md)
        md_refs = [r for r in refs if r.get("mode") == "markdown"]
        pool = md_refs if len(md_refs) >= limit else list(refs)
        by_work: dict[str, list[dict[str, Any]]] = {}
        for r in pool:
            by_work.setdefault(r["work"], []).append(r)
        for rows in by_work.values():
            rng.shuffle(rows)
        chosen: list[dict[str, Any]] = []
        works = sorted(by_work.keys())
        rng.shuffle(works)
        idx_map = {w: 0 for w in works}
        while len(chosen) < min(limit, len(pool)):
            added = False
            for w in works:
                i = idx_map[w]
                if i < len(by_work[w]) and len(chosen) < limit:
                    chosen.append(by_work[w][i])
                    idx_map[w] = i + 1
                    added = True
            if not added:
                break
        rng.shuffle(chosen)
    else:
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
                "work": r["work"],
                "tier": r.get("tier", ""),
                "candidate_1": label_b if flip else label_a,
                "candidate_2": label_a if flip else label_b,
            }
        )
        row = {
            "item": idx,
            "id": rid,
            "work": r["work"],
            "author": r["author"],
            "title": r.get("title", ""),
            "mode": r["mode"],
            "la": r["la"],
            "candidate_1": cand_1,
            "candidate_2": cand_2,
        }
        if r.get("prev_la"):
            row["prev_la"] = r["prev_la"]
        packet_rows.append(row)
        md_lines.append(f"## Item {idx} — {r['author']} ({r['work']}, `{r['mode']}`)\n")
        if r.get("prev_la"):
            md_lines.append(f"**Preceding Latin (context only):**\n> {r['prev_la'][-600:]}\n")
        md_lines.extend(
            [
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


def unblind_ab_verdicts(key_path: Path, verdicts_jsonl: Path) -> dict[str, Any]:
    """Unblind pairwise + GEMBA-MQM verdicts JSONL against key.json."""
    key = {row["item"]: row for row in json.loads(key_path.read_text(encoding="utf-8"))}
    verdicts = [json.loads(ln) for ln in verdicts_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    labels = sorted({v["candidate_1"] for v in key.values()} | {v["candidate_2"] for v in key.values()})
    wins: dict[str, int] = {lb: 0 for lb in labels}
    wins["tie"] = 0
    penalties: dict[str, list[int]] = {lb: [] for lb in labels}
    sev_counts: dict[str, dict[str, int]] = {lb: {"minor": 0, "major": 0, "critical": 0} for lb in labels}
    by_work: dict[str, dict[str, int]] = {}
    details: list[dict[str, Any]] = []

    for v in verdicts:
        item = int(v["item"])
        k = key[item]
        c1, c2 = k["candidate_1"], k["candidate_2"]
        e1 = v.get("candidate_1_errors", [])
        e2 = v.get("candidate_2_errors", [])
        p1, p2 = mqm_penalty(e1), mqm_penalty(e2)
        penalties[c1].append(p1)
        penalties[c2].append(p2)
        for e in e1:
            s = str(e.get("severity", "")).lower()
            if s in sev_counts[c1]:
                sev_counts[c1][s] += 1
        for e in e2:
            s = str(e.get("severity", "")).lower()
            if s in sev_counts[c2]:
                sev_counts[c2][s] += 1

        raw_w = str(v.get("winner", "tie")).strip().lower()
        if raw_w in ("1", "candidate_1", "c1"):
            w_label = c1
        elif raw_w in ("2", "candidate_2", "c2"):
            w_label = c2
        else:
            w_label = "tie"
        wins[w_label] += 1
        wk = k.get("work", "unknown")
        by_work.setdefault(wk, {lb: 0 for lb in labels} | {"tie": 0})[w_label] += 1
        details.append(
            {
                "item": item,
                "id": k["id"],
                "work": wk,
                "winner": w_label,
                f"penalty_{c1}": p1,
                f"penalty_{c2}": p2,
                f"errors_{c1}": e1,
                f"errors_{c2}": e2,
                "rationale": v.get("rationale", ""),
            }
        )

    return {
        "n_items": len(verdicts),
        "wins": wins,
        "mean_mqm_penalty": {lb: round(sum(ps) / max(1, len(ps)), 2) for lb, ps in penalties.items()},
        "total_mqm_penalty": {lb: sum(ps) for lb, ps in penalties.items()},
        "severity_counts": sev_counts,
        "by_work": by_work,
        "details": details,
    }
