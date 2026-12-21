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
  - Explicit tiers (`human_open`, `frontier_strong`, `frontier_flash`, `contributor_frontier`, `excluded`).
  - Weak-model drafts (Haiku / DeepSeek) and archaic public-domain translations (Benziger *Summa*) are explicitly excluded.
  - Website-only contributor works (`contributor_frontier`) are hard-blocked from public benchmark exports (`public_export = false`).
- **Leak-free contiguous splits:** Test sets are frozen by contiguous section spans or whole unseen works *before* training, with automatic purging of author-repeated paragraphs from `train`/`val` followed by a fail-closed leak gate (`section_leaks == 0`, `exact_leaks == 0`, `high_overlap_leaks == 0`).
- **Confidence-guided supervision:** vLLM inference records per-block token log-probabilities (`mean_logprob`, `p10_logprob`, `min_win12_logprob`) so the lowest-confidence ~10–15% of blocks can be routed to a frontier model for revision.

## Dataset (`interpres-bench v0` + Training Corpus)

Built declaratively from [`sources.toml`](sources.toml) via `uv run interpres fetch && uv run interpres build`:

| Split | Blocks | Latin words | English words | Modes (`markdown` / `plain`) | Provenance mix |
|---|---:|---:|---:|---|---|
| `train` | 31,325 | 4,204,342 | 5,743,492 | 25,059 / 6,266 | `human_open` 1,698 · `frontier_strong` 6,617 · `frontier_flash` 13,030 · `contributor_frontier` 9,980 |
| `val` | 1,006 | 134,874 | 184,978 | 805 / 201 | Stratified across all training works |
| `test` (full) | 4,084 | 478,548 | 658,359 | 4,084 / 0 | 10 held-out works (2 completely unseen authors/works) |
| **`test_bench`** (public) | **176** | **15,570** | **21,904** | **128 / 48** | **8 public-license works** (`human_open` 44 · `frontier_strong` 44 · `frontier_flash` 88) |

*Data cleaning:* 9,491 inline Latin glosses (`[*term*]`) stripped automatically across targets (9,191 in *Summa Prima Pars*, 112 in *Ordinatio*, 109 in Poinsot, 79 in Cajetan); Vetera Novis internal wiki links (`[[display|slug]]`) unwrapped to plain display text; hard PDF single-line wraps, Vatican `((...))` double-parentheses, and Simpson editorial tags (`[n.466]`, `[*Interpolation*]`) normalized; `Editor's note` parity enforced in both data build and scoring; 26 author-repeated train paragraphs overlapping test purged before the fail-closed leak gate.

## Benchmarks (`test_bench`, 176 blocks / 8 public works)

Open models served in `bfloat16` via vLLM on Modal (`temperature=0`, `enable_thinking=False` for Qwen3/3.5, `language_model_only=True` for Qwen3.5). Frontier baselines (`Claude Sonnet 5.5` and `Gemini Helium`) ran strictly blind on `test_bench_blind.jsonl` (zero access to references). Evaluated with `interpres score` (Layer 1 deterministic gates + Layer 2 `chrF++` + log-probability triage) and paired work-clustered bootstrap (`bench/paired.py`).

| Model | Route / GPU | `chrF++` (ALL) | `markdown` (128) | `plain` (48) | Human gold (`human_open`, 44) | `gate_pass` | `fn` parity | `cite` recall | Latin leak | Speed (out tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Unbabel/Tower-Plus-9B` (zero-shot, v1 prompt) | Modal L40S | 65.62 | 65.35 | 66.36 | 63.91 | 84.1% | 90.3% | 92.9% | 0.6% | 769 |
| `Qwen/Qwen3.5-4B` (zero-shot, v2 prompt) | Modal A10 | 66.00 | 65.24 | 68.02 | 64.27 | 90.3% | 95.5% | 95.5% | 4.5% | 959 |
| `Qwen/Qwen3-8B` (zero-shot, v2 prompt) | Modal L40S | 66.14 | 65.70 | 67.30 | 64.14 | 94.9% | 99.4% | 95.5% | 2.8% | 1,798 |
| `Qwen/Qwen3.5-9B` (zero-shot, v2 prompt) | Modal L40S | 69.23 | 69.23 | 69.24 | 65.38 | 97.7% | 97.7% | 92.0% | 0.0% | 1,480 |
| **`Qwen/Qwen3.5-9B` + 40-step LoRA smoke** (<5% of 1 ep) | Modal L40S | **74.11** | **74.05** | **74.27** | **68.34** | **100.0%** | **100.0%** | **99.4%** | **0.0%** | 1,314 |
| `Gemini Helium` (blind frontier target) | Frontier | 76.17 | 75.90 | 76.86 | 69.35 | 100.0% | 100.0% | 100.0% | 0.0% | — |
| `Claude Sonnet 5.5` (blind frontier target) | Frontier | 76.54 | 76.46 | 76.74 | 69.81 | 100.0% | 100.0% | 100.0% | 0.0% | — |

*Key statistical findings (work-clustered 95% bootstrap CIs via `bench/paired.py`):*
- **Frontier targets:** `Claude Sonnet 5.5` (`76.54`) and `Gemini Helium` (`76.17`) are statistically tied (`-0.50 chrF++`, 95% CI `[-1.35, +0.47]`, inside noise), both hitting `100.0%` gate pass and `100.0%` citation recall. *(Provenance note: Torquemada references were originally drafted by Sonnet 5.5; `human_open` Simpson references are independent of all LLMs.)*
- **Base model selection:** Zero-shot `Qwen/Qwen3.5-9B` significantly beats `Qwen3.5-4B` (`+3.33 chrF++`, 95% CI `[+1.36, +5.87]`), `Qwen3-8B` (`+4.21`, `[+1.73, +6.63]`), and `Tower-Plus-9B` (`+2.90`, `[+1.45, +4.45]`).
- **40-step LoRA smoke (~$0.50 on A100-80GB):** Closes **~65% of the entire zero-shot gap to Claude Sonnet 5.5 and Gemini Helium** (`69.23 → 74.11` vs `76.17 / 76.54`), reaching **100.0% deterministic gate pass** and landing within **1.0–1.5 chrF++** of both frontier models on pure human Simpson gold (`68.34` vs `69.35 / 69.81`) and within **1.0–1.8 chrF++** on unseen works (*Posterior Analytics* `76.62` vs Sonnet `77.64`; Poinsot *De Anima* `75.68` vs Helium `77.17`).
- **Log-probability triage:** `Spearman(mean_logprob, chrF++) = +0.34..+0.36` (`p < 1e-4`); the bottom-15% lowest-confidence blocks average **~6.6 chrF++ lower** than the top 85% (`68.68` vs `75.27` on the 40-step smoke), giving a free uncertainty signal for selective frontier-model revision.
- **Caveat:** `chrF++` measures surface/morphological agreement, not deep philosophical fidelity. Layer 3 blind cross-family `GEMBA-MQM` judging (`src/interpres/judge.py`) and human spot-checks remain required before declaring a production model.

## Training & Serving Economics (Measured on Modal)

Training uses **length-bucketed dynamic micro-batching** (`2.4–2.9%` padding waste, zero cross-example recurrent state bleed in Qwen3.5's hybrid Gated DeltaNet linear-attention layers), exact BPE prompt-boundary `-100` masking, frozen vision encoder, and fused AdamW:

| Run (`Qwen/Qwen3.5-9B`, LoRA `r=32`, 80.2M trainable params) | GPU | Peak VRAM | Pad waste | Throughput | Val loss (step 0 → end) | Est. cost / 1M train tok |
|---|---|---:|---:|---:|---|---:|
| 40-step smoke (`max_tokens_mb=6144`, `accum=4`) | A100-80GB | 40.3 GB | 2.38% | 1,483 tok/s | `0.7131 → 0.5531` | ~$0.55 |
| 20-step smoke (`max_tokens_mb=10240`, `accum=4`) | H200 | 54.9 GB | 2.86% | **2,967 tok/s** | `0.7132 → 0.5829` | **~$0.50** |

- **Inference cost (measured):** `Qwen3.5-9B` on L40S runs at ~1,314–1,480 output tok/s even on a small 176-block batch (**~$0.41 / 1M output tokens** once amortized over a full treatise—roughly **2–3× cheaper than Gemini Flash Batch / DeepSeek** and **10–35× cheaper than Haiku/Sonnet**).
- **Next training optimizations (unmeasured):** Installing `causal_conv1d` (currently falling back to reference PyTorch) and fused chunked cross-entropy (`liger-kernel`, avoiding `[B, T, 248320]` fp32 logits allocation) should cut full-epoch H200 LoRA cost from `~$7` to `~$3.50–$4.80`.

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
