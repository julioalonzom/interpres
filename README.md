# interpres

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Scholastic Latin-to-English machine translation: provenance-gated dataset pipeline, multi-layer evaluation suite, and fine-tuning/serving stack on Modal.

`interpres` is the translation companion to [`lector`](https://github.com/julioalonzom/lector). Where `lector` fine-tunes a small VLM to match frontier models on page-level diplomatic OCR of early-modern Latin print, `interpres` builds the data infrastructure, frozen stratified benchmark (`interpres-bench`), and Modal training/vLLM serving pipeline for fine-tuning small open-weight LLMs (4B–9B) on medieval and early-modern scholastic philosophy and theology (Aquinas, Duns Scotus, William de la Mare, Cajetan, Soto, Álvarez, Torquemada, John of St. Thomas, Salmanticenses).

## Design Principles

- **Two explicit output modes:**
  - `markdown` (Vetera Novis house style): 1:1 block alignment, Markdown emphasis, inline footnotes (`^[...]`) in exact document order, preserved printed citation numerals, translated embedded quotations, **zero bracketed Latin glosses** (`[*term*]`).
  - `plain`: clean plain prose with Markdown markup, footnotes, and glosses stripped—useful for any downstream plain-text Latin translation workload.
- **Embarrassingly parallel discourse context:** Each block receives only a capped trailing slice (~600 chars) of the *preceding Latin paragraph* in the system message (never the preceding English). This preserves pronoun/argument continuity while allowing vLLM to batch every paragraph of a book in parallel without echoing headers or translating context *(accepted tradeoff: risks minor term drift across paragraphs in exchange for 100% parallel vLLM batching; noted for potential future revision)*.
- **Fail-closed provenance & rights (`sources.toml`):**
  - Explicit tiers (`human_expert`, `human_open`, `human_verified`, `frontier_strong`, `frontier_flash`, `contributor_frontier`, `excluded`).
  - Weak-model drafts (Haiku / DeepSeek) and archaic public-domain translations (Benziger *Summa*) are explicitly excluded.
  - Website-only contributor works (`contributor_frontier`) are hard-blocked from public benchmark exports (`public_export = false`).
- **Leak-free contiguous splits:** Test sets are frozen by contiguous section spans or whole unseen works *before* training, with automatic purging of author-repeated paragraphs from `train`/`val` followed by a fail-closed leak gate (`section_leaks == 0`, `exact_leaks == 0`, `high_overlap_leaks == 0`).
- **Confidence-guided supervision:** vLLM inference records per-block token log-probabilities (`mean_logprob`, `p10_logprob`, `min_win12_logprob`) so the lowest-confidence ~10–15% of blocks can be routed to a frontier model for revision.

## Dataset (`interpres-bench v0` + Training Corpus)

Built declaratively from [`sources.toml`](sources.toml) via `uv run interpres fetch && uv run interpres build`:

| Split | Blocks | Latin words | English words | Modes (`markdown` / `plain`) | Provenance mix |
|---|---:|---:|---:|---|---|
| `train` | 31,649 | 4,240,860 | 5,794,415 | 25,319 / 6,330 | `human_expert` 12 · `human_open` 1,698 · `human_verified` 313 · `frontier_strong` 6,617 · `contributor_frontier` 9,979 · `frontier_flash` 13,030 |
| `val` | 1,006 | 134,874 | 184,978 | 805 / 201 | Stratified across all training works |
| `test` (full) | 4,084 | 478,548 | 658,359 | 4,084 / 0 | 10 held-out works (2 completely unseen authors/works) |
| **`test_bench`** (public) | **176** | **15,570** | **21,904** | **128 / 48** | **8 public-license works** (`human_open` 44 · `frontier_strong` 44 · `frontier_flash` 88) |

*Data cleaning:* 9,491 inline Latin glosses (`[*term*]`) stripped automatically across targets (9,191 in *Summa Prima Pars*, 112 in *Ordinatio*, 109 in Poinsot, 79 in Cajetan); Vetera Novis internal wiki links (`[[display|slug]]`) unwrapped to plain display text; hard PDF single-line wraps, Vatican `((...))` double-parentheses, and Simpson editorial tags (`[n.466]`, `[*Interpolation*]`) normalized; `Editor's note` parity enforced in both data build and scoring; 27 author-repeated train paragraphs overlapping test purged before the fail-closed leak gate.

## Published Model: [`julioalonzom/interpres-9b-v1`](https://huggingface.co/julioalonzom/interpres-9b-v1)

Fine-tuned from `Qwen/Qwen3.5-9B` (LoRA `r=64`, merged weights, Apache-2.0) in **56 minutes** on 1× Modal H200 (`8,189 tok/s`, `~$4.25` GPU cost).

## Benchmarks (`test_bench`, 176 blocks / 8 public works)

Open models served in `bfloat16` via vLLM on Modal (`temperature=0`, `enable_thinking=False` for Qwen3/3.5, `language_model_only=True` for Qwen3.5). Frontier baselines (`Claude Sonnet 5.5` and `Gemini Helium`) ran strictly blind on `test_bench_blind.jsonl` (zero access to references). Evaluated with `interpres score` (Layer 1 deterministic gates + Layer 2 `chrF++` + log-probability triage), paired work-clustered bootstrap (`bench/paired.py`), and Layer 3 blind GEMBA-MQM judgment (`src/interpres/judge.py`).

| Model | Route / GPU | `chrF++` (ALL) | `markdown` (128) | `plain` (48) | Human gold (`human_open`, 44) | `gate_pass` | `fn` parity | `cite` recall | Latin leak | Speed (out tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Unbabel/Tower-Plus-9B` (zero-shot, v1 prompt) | Modal L40S | 65.62 | 65.35 | 66.36 | 63.91 | 84.1% | 90.3% | 92.9% | 0.6% | 769 |
| `Qwen/Qwen3.5-4B` (zero-shot, v2 prompt) | Modal A10 | 66.00 | 65.24 | 68.02 | 64.27 | 90.3% | 95.5% | 95.5% | 4.5% | 959 |
| `Qwen/Qwen3-8B` (zero-shot, v2 prompt) | Modal L40S | 66.14 | 65.70 | 67.30 | 64.14 | 94.9% | 99.4% | 95.5% | 2.8% | 1,798 |
| `Qwen/Qwen3.5-9B` (zero-shot, v2 prompt) | Modal L40S | 69.23 | 69.23 | 69.24 | 65.38 | 97.7% | 97.7% | 92.0% | 0.0% | 1,480 |
| `Qwen/Qwen3.5-9B` + 40-step LoRA smoke (<5% of 1 ep) | Modal L40S | 74.11 | 74.05 | 74.27 | 68.34 | 100.0% | 100.0% | 99.4% | 0.0% | 1,314 |
| **`interpres-9b-v1` (`ft1`, step 300 merged)** | Modal L40S | **75.82** | **75.61** | **76.40** | **73.14** | **100.0%** | **100.0%** | 94.3% | **0.0%** | **1,316** |
| `Gemini Helium` (blind frontier target) | Frontier | 76.17 | 75.90 | 76.86 | 69.35 | 100.0% | 100.0% | 100.0% | 0.0% | — |
| `Claude Sonnet 5.5` (blind frontier target) | Frontier | 76.54 | 76.46 | 76.74 | 69.81 | 100.0% | 100.0% | 100.0% | 0.0% | — |

### Layer 3 Blind GEMBA-MQM Audit (`interpres-9b-v1` vs. `Gemini Helium`, 20 stratified passages)

A strictly blind randomized A/B evaluation across all 8 works (judged by Gemini Neon High with zero access to keys or references):

| Model | Pairwise wins (of 20) | Minor (`-1`) | Major (`-5`) | Critical (`-25`) | Mean MQM Penalty (lower = better) |
|---|---:|---:|---:|---:|---:|
| **Gemini Helium** | **17** | 7 | **0** | **0** | **0.35** |
| **`interpres-9b-v1`** | **1** (+ 2 ties) | 26 | 16 | 3 | 9.05 |

*Key findings:*
- **Why Layer 3 matters:** On `chrF++` alone, `interpres-9b-v1` (`75.82`) is statistically tied with both `Gemini Helium` (`-0.35`, 95% CI `[-2.75, +1.99]`) and `Claude Sonnet 5.5` (`-0.85`, `[-3.48, +1.55]`), and beats both by `+3.3..+3.8 chrF++` on Simpson's human gold. Under blind GEMBA-MQM, however, `Gemini Helium` still clearly leads on hard medieval/Baroque Latin syntax (`0` major/critical errors vs. `16` major / `3` critical for `v1`).
- **Actionable root cause discovered:** 2× upsampling Peter Simpson (`human_open=2`) taught `v1` his idiosyncratic `ratio → "idea"` rendering (inflating `chrF++` on *Ordinatio* while incurring MQM terminology errors), alongside genuine 9B Latin-parsing gaps (`tantum bonum`, `non modo nostro`, negation flips in `retractata`).
- **Log-probability triage:** `Spearman(mean_logprob, chrF++) = +0.5345` (`p < 1e-13`), separating top-85% confident blocks (`77.62 chrF++`) from bottom-15% (`69.34 chrF++`) by `+8.28` points.
- **Verdict for `v1`:** Excellent ultra-cheap first-pass drafter (`~$0.34–$0.38 / book`, 10–13× cheaper than 2027 Gemini Flash Batch) when paired with frontier/human review; not yet a drop-in unsupervised replacement for Gemini Helium.

## Training & Serving Economics (Measured on Modal)

Training uses **length-bucketed dynamic micro-batching** (`2.36%` padding waste, zero cross-example recurrent state bleed in Qwen3.5's hybrid Gated DeltaNet linear-attention layers), exact BPE prompt-boundary `-100` masking, frozen vision encoder, **supervised-only chunked cross-entropy** (exact `diff=0.000000` over the 248k vocab), compiled **`causal-conv1d==1.7.0`** (SM90) + `flash-linear-attention`, `grad_ckpt=False`, and fused AdamW:

| Run (`Qwen/Qwen3.5-9B`, LoRA) | GPU | Peak VRAM | Pad waste | Throughput | Val loss (step 0 → best) | Est. cost / 1M train tok |
|---|---|---:|---:|---:|---|---:|
| 40-step baseline smoke (`r=32`, `max_tokens_mb=6144`) | A100-80GB | 40.3 GB | 2.38% | 1,483 tok/s | `0.7131 → 0.5531` | ~$0.55 |
| 20-step baseline smoke (`r=32`, `max_tokens_mb=10240`) | H200 | 54.9 GB | 2.86% | 2,967 tok/s | `0.7132 → 0.5829` | ~$0.50 |
| **Full `ft1` (`interpres-9b-v1`, `r=64`, chunked CE + `causal_conv1d`, `grad_ckpt=False`)** | **H200** | **99.6 GB** | **2.36%** | **8,189 tok/s** | **`0.5408 → 0.3033` (@300)** | **~$0.16** |

- **5.5× training speedup (3.4× lower cost/token):** Supervised chunked CE + compiled `causal_conv1d` + `grad_ckpt=False` lifted throughput from `1,483 → 8,189 tok/s`, completing a full 1.35-epoch run (25.6M tokens) with validation-loss early stopping in **56 minutes (`~$4.25` GPU cost)**.
- **Inference cost (measured):** `interpres-9b-v1` on L40S runs at `1,316` output tok/s (`~$0.34–$0.38` per 300k-word treatise — **10–13× cheaper** than Jan 2027 Gemini 3.8 Flash Batch).

## Quickstart

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest -q

# 1. Fetch works declared in sources.toml (cached under cache/api/)
uv run interpres fetch

# 2. Build leak-checked train/val/test/test_bench JSONLs
uv run interpres build

# 3. Export public-safe benchmark split (excludes website-only works)
uv run interpres export-bench

# 4. Score predictions and compare runs with paired bootstrap CIs
uv run interpres score data/test_bench.jsonl runs/my-run.jsonl --json runs/my-run.score.json
uv run python bench/paired.py runs/base.score.json runs/ft.score.json

# 5. Generate a randomized blind A/B packet for human or GEMBA-MQM judging
uv run interpres blind-ab data/test_bench.jsonl runs/base.jsonl runs/ft.jsonl --out runs/ab-packet
```

### Modal cloud commands

```bash
uv run modal run cloud/mt.py::upload
uv run modal run cloud/mt.py::predict --model Qwen/Qwen3.5-9B --name zs-qwen35-9b --gpu l40s
uv run modal run cloud/mt.py::train --model Qwen/Qwen3.5-9B --name ft1 --mode lora --gpu h200 --epochs 1.5
```

## License

Code is licensed under the [Apache License 2.0](LICENSE). Text corpora fetched via `sources.toml` retain their individual licenses and permissions declared in each work's provenance record.
