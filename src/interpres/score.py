"""Evaluation suite for scholastic Latin-to-English translation.

Layer 1 — Deterministic structural & house-style gates (100% of blocks):
  - block_parity: predicted output stays a single aligned block
  - footnote_parity: exact match of inline ``^[...]`` footnote count
  - citation_fidelity: share of source citation numerals preserved in output
  - latin_leak: block contains an untranslated Latin run (>=5 words, >=3 strong Latin tokens)
  - gloss_leak: block emits unwanted bracketed Latin glosses ``[*...*]``
  - loop: degenerate repetition loop
  - length_ratio_ok: output/source character ratio within [0.45, 3.0]

Layer 2 — Reference-based metrics & confidence calibration:
  - chrF++ (corpus and per-block) via sacrebleu, broken down by mode, genre, tier, and work
  - Log-probability calibration (Spearman rho vs block chrF++ and gate failures) when
    predictions carry vLLM ``mean_logprob`` / ``min_window_logprob`` metadata.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np
from sacrebleu.metrics import CHRF
from scipy.stats import spearmanr

from interpres.text import (
    count_editors_notes,
    count_latin_glosses,
    extract_citation_numerals,
    extract_footnotes,
    find_latin_leaks,
    has_loop,
    split_blocks,
    to_plain,
)

_CHRF = CHRF(word_order=2)  # chrF++


def score_block(ref_rec: dict[str, Any], pred_text: str) -> dict[str, Any]:
    """Compute Layer 1 gates and Layer 2 segment chrF++ for a single translated block."""
    mode = ref_rec["mode"]
    la = ref_rec["la"]
    ref = ref_rec["en"]
    pred = pred_text.strip()

    pred_blocks = split_blocks(pred)
    block_parity = len(pred_blocks) == 1

    fn_la = len(extract_footnotes(la)) if mode == "markdown" else 0
    fn_pred = len(extract_footnotes(pred))
    footnote_parity = (fn_pred == fn_la) if mode == "markdown" else (fn_pred == 0)

    ed_la = count_editors_notes(la) if mode == "markdown" else 0
    ed_pred = count_editors_notes(pred)
    editors_note_parity = (ed_pred == ed_la) if mode == "markdown" else (ed_pred == 0)

    cites_la = Counter(extract_citation_numerals(la))
    cites_pred = Counter(extract_citation_numerals(pred))
    if cites_la:
        matched = sum(min(cites_la[k], cites_pred[k]) for k in cites_la)
        citation_recall = matched / sum(cites_la.values())
    else:
        citation_recall = 1.0

    leaks = find_latin_leaks(pred)
    latin_leak = len(leaks) > 0
    gloss_leak = count_latin_glosses(pred) > 0
    loop = has_loop(pred)

    ratio = len(pred) / max(1, len(la))
    length_ratio_ok = 0.45 <= ratio <= 3.0

    # Plain-mode gate: also check no Markdown emphasis leaked
    markup_leak = False
    if mode == "plain":
        markup_leak = ("**" in pred) or ("^[" in pred)

    # Compare chrF++ on plain text for pure translation quality AND raw text for formatting
    seg_chrf_raw = _CHRF.sentence_score(pred, [ref]).score if pred else 0.0
    seg_chrf_plain = _CHRF.sentence_score(to_plain(pred), [to_plain(ref)]).score if pred else 0.0

    gate_pass = (
        block_parity
        and footnote_parity
        and editors_note_parity
        and not latin_leak
        and not gloss_leak
        and not loop
        and length_ratio_ok
        and not markup_leak
    )

    return {
        "id": ref_rec["id"],
        "work": ref_rec["work"],
        "genre": ref_rec["genre"],
        "tier": ref_rec["tier"],
        "mode": mode,
        "chrf_raw": round(seg_chrf_raw, 3),
        "chrf_plain": round(seg_chrf_plain, 3),
        "block_parity": block_parity,
        "footnote_parity": footnote_parity,
        "editors_note_parity": editors_note_parity,
        "citation_recall": round(citation_recall, 4),
        "latin_leak": latin_leak,
        "latin_leak_spans": leaks[:2],
        "gloss_leak": gloss_leak,
        "markup_leak": markup_leak,
        "loop": loop,
        "length_ratio": round(ratio, 3),
        "length_ratio_ok": length_ratio_ok,
        "gate_pass": gate_pass,
    }


def _aggregate(
    rows: list[dict[str, Any]],
    refs_by_id: dict[str, dict[str, Any]],
    preds_by_id: dict[str, str],
) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    hyps_raw = [preds_by_id[r["id"]].strip() for r in rows]
    refs_raw = [refs_by_id[r["id"]]["en"].strip() for r in rows]
    hyps_plain = [to_plain(h) for h in hyps_raw]
    refs_plain = [to_plain(r) for r in refs_raw]

    corpus_chrf_raw = _CHRF.corpus_score(hyps_raw, [refs_raw]).score
    corpus_chrf_plain = _CHRF.corpus_score(hyps_plain, [refs_plain]).score

    cite_vals = [r["citation_recall"] for r in rows]
    return {
        "n": n,
        "chrf_raw": round(corpus_chrf_raw, 2),
        "chrf_plain": round(corpus_chrf_plain, 2),
        "mean_seg_chrf": round(float(np.mean([r["chrf_plain"] for r in rows])), 2),
        "median_seg_chrf": round(float(np.median([r["chrf_plain"] for r in rows])), 2),
        "gate_pass_rate": round(sum(r["gate_pass"] for r in rows) / n, 4),
        "block_parity": round(sum(r["block_parity"] for r in rows) / n, 4),
        "footnote_parity": round(sum(r["footnote_parity"] for r in rows) / n, 4),
        "citation_recall": round(float(np.mean(cite_vals)), 4),
        "latin_leak_rate": round(sum(r["latin_leak"] for r in rows) / n, 4),
        "gloss_leak_rate": round(sum(r["gloss_leak"] for r in rows) / n, 4),
        "loop_rate": round(sum(r["loop"] for r in rows) / n, 4),
    }


def score_predictions(ref_jsonl: Path, pred_jsonl: Path) -> dict[str, Any]:
    """Score a predictions JSONL against a reference JSONL."""
    refs: list[dict[str, Any]] = []
    with ref_jsonl.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                refs.append(json.loads(line))
    refs_by_id = {r["id"]: r for r in refs}

    preds_raw: dict[str, dict[str, Any]] = {}
    with pred_jsonl.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                preds_raw[rec["id"]] = rec

    missing = [r["id"] for r in refs if r["id"] not in preds_raw]
    if missing:
        raise ValueError(f"Predictions missing {len(missing)}/{len(refs)} ids, e.g. {missing[:3]}")

    preds_text = {rid: preds_raw[rid].get("prediction", "") for rid in refs_by_id}
    rows: list[dict[str, Any]] = []
    for ref in refs:
        rid = ref["id"]
        row = score_block(ref, preds_text[rid])
        pmeta = preds_raw[rid]
        if "mean_logprob" in pmeta and pmeta["mean_logprob"] is not None:
            row["mean_logprob"] = pmeta["mean_logprob"]
        if "p10_logprob" in pmeta and pmeta["p10_logprob"] is not None:
            row["p10_logprob"] = pmeta["p10_logprob"]
        rows.append(row)

    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_genre: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_work: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_mode[r["mode"]].append(r)
        by_tier[r["tier"]].append(r)
        by_genre[r["genre"]].append(r)
        by_work[r["work"]].append(r)

    # Confidence / logprob calibration diagnostics (if present)
    lp_rows = [r for r in rows if "mean_logprob" in r]
    confidence_report: dict[str, Any] = {}
    if len(lp_rows) >= 10:
        lps = np.array([r["mean_logprob"] for r in lp_rows], dtype=float)
        chrfs = np.array([r["chrf_plain"] for r in lp_rows], dtype=float)
        fails = np.array([0.0 if r["gate_pass"] else 1.0 for r in lp_rows], dtype=float)
        rho_chrf, p_chrf = spearmanr(lps, chrfs)
        # Bottom 15% confidence bucket vs rest
        cut = float(np.quantile(lps, 0.15))
        low_mask = lps <= cut
        confidence_report = {
            "n_with_logprobs": len(lp_rows),
            "mean_logprob": round(float(np.mean(lps)), 4),
            "spearman_lp_vs_chrf": round(float(rho_chrf), 4) if not np.isnan(rho_chrf) else None,
            "p_value": round(float(p_chrf), 4) if not np.isnan(p_chrf) else None,
            "bottom15_mean_chrf": round(float(np.mean(chrfs[low_mask])), 2),
            "top85_mean_chrf": round(float(np.mean(chrfs[~low_mask])), 2),
            "bottom15_gate_fail_rate": round(float(np.mean(fails[low_mask])), 4),
            "top85_gate_fail_rate": round(float(np.mean(fails[~low_mask])), 4),
        }

    return {
        "overall": _aggregate(rows, refs_by_id, preds_text),
        "by_mode": {k: _aggregate(v, refs_by_id, preds_text) for k, v in sorted(by_mode.items())},
        "by_tier": {k: _aggregate(v, refs_by_id, preds_text) for k, v in sorted(by_tier.items())},
        "by_genre": {k: _aggregate(v, refs_by_id, preds_text) for k, v in sorted(by_genre.items())},
        "by_work": {k: _aggregate(v, refs_by_id, preds_text) for k, v in sorted(by_work.items())},
        "confidence": confidence_report,
        "blocks": rows,
    }


def format_report(res: dict[str, Any], name: str = "") -> str:
    ov = res["overall"]
    lines = [f"=== interpres score: {name or 'run'} ==="]
    lines.append(
        f"ALL (n={ov['n']}): chrF++={ov['chrf_plain']:.2f} (raw {ov['chrf_raw']:.2f}, "
        f"med {ov['median_seg_chrf']:.2f}) | gate_pass={ov['gate_pass_rate']*100:.1f}% | "
        f"blk={ov['block_parity']*100:.1f}% fn={ov['footnote_parity']*100:.1f}% "
        f"cite={ov['citation_recall']*100:.1f}% leak={ov['latin_leak_rate']*100:.1f}% "
        f"gloss={ov['gloss_leak_rate']*100:.1f}% loop={ov['loop_rate']*100:.1f}%"
    )
    lines.append("\nBy mode:")
    for k, m in res["by_mode"].items():
        lines.append(
            f"  {k:10s} (n={m['n']:3d}): chrF++={m['chrf_plain']:5.2f} (raw {m['chrf_raw']:5.2f}) | "
            f"gate={m['gate_pass_rate']*100:5.1f}% | fn={m['footnote_parity']*100:5.1f}% | "
            f"leak={m['latin_leak_rate']*100:4.1f}% | gloss={m['gloss_leak_rate']*100:4.1f}%"
        )
    lines.append("\nBy provenance tier (reference source):")
    for k, m in res["by_tier"].items():
        lines.append(
            f"  {k:18s} (n={m['n']:3d}): chrF++={m['chrf_plain']:5.2f} | "
            f"gate={m['gate_pass_rate']*100:5.1f}% | leak={m['latin_leak_rate']*100:4.1f}%"
        )
    lines.append("\nBy genre:")
    for k, m in res["by_genre"].items():
        lines.append(
            f"  {k:18s} (n={m['n']:3d}): chrF++={m['chrf_plain']:5.2f} | "
            f"gate={m['gate_pass_rate']*100:5.1f}% | leak={m['latin_leak_rate']*100:4.1f}%"
        )
    if res.get("confidence"):
        c = res["confidence"]
        lines.append(
            f"\nLog-probability triage (n={c['n_with_logprobs']}): "
            f"Spearman(lp, chrF++)={c['spearman_lp_vs_chrf']} (p={c['p_value']}) | "
            f"bottom-15% chrF++={c['bottom15_mean_chrf']:.2f} (fail {c['bottom15_gate_fail_rate']*100:.1f}%) "
            f"vs top-85% chrF++={c['top85_mean_chrf']:.2f} (fail {c['top85_gate_fail_rate']*100:.1f}%)"
        )
    return "\n".join(lines)
