"""Modal cloud inference (vLLM) and optimized SFT training for interpres.

Commands:
    uv run modal run cloud/mt.py::upload
    uv run modal run cloud/mt.py::predict --model Qwen/Qwen3.5-4B --name zs-qwen35-4b
    uv run modal run cloud/mt.py::predict_l40s --model Qwen/Qwen3.5-9B --name zs-qwen35-9b
    uv run modal run cloud/mt.py::smoke_train --model Qwen/Qwen3.5-9B --mode lora --steps 30
    uv run modal run cloud/mt.py::train --model Qwen/Qwen3.5-9B --name ft1 --mode lora --epochs 2

Design notes:
- Uses `hf-cache` volume (shared with lector) plus dedicated `interpres-data` and `interpres-ckpt`.
- vLLM inference enables prefix caching (huge win when sharing one concise system prompt across
  thousands of blocks), captures per-block token log-probabilities for confidence triage, and uses
  `--language-model-only` for natively multimodal Qwen3.5 backbones.
- Training uses **length-bucketed dynamic micro-batching** (<5% padding waste, zero cross-example
  recurrent state bleed in Qwen3.5's Gated DeltaNet linear-attention layers), exact BPE prompt-boundary
  masking (`-100`), fused AdamW, and `bf16` autocast with optional LoRA or full fine-tuning.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import modal

app = modal.App("interpres-mt")
data_vol = modal.Volume.from_name("interpres-data", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("interpres-ckpt", create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)

VOLS = {"/data": data_vol, "/ckpt": ckpt_vol, "/hf": hf_vol}

# Inference image: debian_slim + vllm (same proven pattern as lector; avoids vllm-openai ENTRYPOINT conflict)
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "huggingface-hub>=0.30.0", "numpy>=2.0.0")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("interpres")
)

# Training image: lightweight PyTorch + Transformers 5 + PEFT + flash-linear-attention
train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.13.0",
        "transformers==5.19.0",
        "accelerate>=1.4.0",
        "peft>=0.15.0",
        "kernels",
        "flash-linear-attention",
        "numpy>=2.0.0",
        "sacrebleu>=2.5.0",
        "scipy>=1.14.0",
    )
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("interpres")
)


def _is_qwen35(model_name: str) -> bool:
    low = model_name.lower()
    return "qwen3.5" in low or "qwen3_5" in low


def _is_qwen3_family(model_name: str) -> bool:
    low = model_name.lower()
    return "qwen3" in low


def _is_translategemma(model_name: str) -> bool:
    return "translategemma" in model_name.lower()


def _format_vllm_messages(rec: dict[str, Any], model_name: str) -> list[dict[str, Any]]:
    from interpres.prompts import build_messages

    if _is_translategemma(model_name):
        # TranslateGemma expects structured source/target language tags
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "source_lang_code": "la",
                        "target_lang_code": "en",
                        "text": rec["la"],
                    }
                ],
            }
        ]
    work_hint = f"{rec['author']}, {rec['title']}"
    return build_messages(
        rec["la"],
        rec.get("prev_la"),
        mode=rec["mode"],
        work_hint=work_hint,
        target_en=None,
    )


def _run_vllm_predict(
    model_name: str,
    split_file: str = "/data/test_bench.jsonl",
    out_file: str = "/ckpt/preds/out.jsonl",
    max_tokens: int = 1600,
    temperature: float = 0.0,
    max_model_len: int = 4096,
    limit: int = 0,
) -> dict[str, Any]:
    import numpy as np
    from vllm import LLM, SamplingParams

    t0 = time.time()
    src = model_name
    if model_name.startswith("ckpt:"):
        src = f"/ckpt/{model_name[5:]}"
        if (Path(src) / "model").is_dir():
            src = str(Path(src) / "model")
    records = [json.loads(ln) for ln in Path(split_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit > 0:
        records = records[:limit]

    is_q35 = _is_qwen35(model_name) or _is_qwen35(src)
    is_q3 = _is_qwen3_family(model_name) or _is_qwen3_family(src)
    cfg_p = Path(src) / "config.json"
    if cfg_p.exists():
        mt = json.loads(cfg_p.read_text(encoding="utf-8")).get("model_type", "").lower()
        if "qwen3_5" in mt:
            is_q35 = True
            is_q3 = True
        elif "qwen3" in mt:
            is_q3 = True

    llm_kwargs: dict[str, Any] = {
        "model": src,
        "dtype": "bfloat16",
        "max_model_len": max_model_len,
        "enable_prefix_caching": True,
        "gpu_memory_utilization": 0.90,
        "trust_remote_code": False,
    }
    if is_q35:
        llm_kwargs["language_model_only"] = True

    llm = LLM(**llm_kwargs)
    load_s = time.time() - t0

    params = SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        logprobs=1,
    )

    chats = [_format_vllm_messages(r, model_name) for r in records]
    chat_kwargs: dict[str, Any] = {}
    if is_q3:
        chat_kwargs["chat_template_kwargs"] = {"enable_thinking": False}

    t1 = time.time()
    outputs = llm.chat(chats, sampling_params=params, **chat_kwargs)
    gen_s = time.time() - t1

    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_out_tokens = 0
    with out_path.open("w", encoding="utf-8") as f:
        for rec, out in zip(records, outputs):
            comp = out.outputs[0]
            text = comp.text.strip()
            tok_lps: list[float] = []
            if comp.logprobs:
                for step_lp, tid in zip(comp.logprobs, comp.token_ids):
                    if step_lp and tid in step_lp:
                        tok_lps.append(float(step_lp[tid].logprob))
            total_out_tokens += len(comp.token_ids)
            mean_lp = float(np.mean(tok_lps)) if tok_lps else None
            p10_lp = float(np.percentile(tok_lps, 10)) if tok_lps else None
            # Sliding 12-token window minimum logprob (catches localized mistranslation/hallucination)
            min_win_lp = None
            if len(tok_lps) >= 12:
                arr = np.array(tok_lps, dtype=float)
                wins = np.convolve(arr, np.ones(12) / 12.0, mode="valid")
                min_win_lp = float(np.min(wins))
            elif tok_lps:
                min_win_lp = mean_lp

            row = {
                "id": rec["id"],
                "work": rec["work"],
                "mode": rec["mode"],
                "model": model_name,
                "prediction": text,
                "n_tokens": len(comp.token_ids),
                "mean_logprob": round(mean_lp, 5) if mean_lp is not None else None,
                "p10_logprob": round(p10_lp, 5) if p10_lp is not None else None,
                "min_win12_logprob": round(min_win_lp, 5) if min_win_lp is not None else None,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    ckpt_vol.commit()
    return {
        "model": model_name,
        "n_blocks": len(records),
        "total_out_tokens": total_out_tokens,
        "load_s": round(load_s, 1),
        "gen_s": round(gen_s, 1),
        "tok_per_s": round(total_out_tokens / max(0.01, gen_s), 1),
        "out_file": out_file,
    }


@app.function(image=vllm_image, gpu="A10", memory=16384, timeout=1800, volumes=VOLS, secrets=[modal.Secret.from_name("huggingface")])
def _predict_a10(
    model_name: str,
    split_file: str,
    out_file: str,
    max_tokens: int = 1600,
    temperature: float = 0.0,
    max_model_len: int = 4096,
    limit: int = 0,
) -> dict[str, Any]:
    return _run_vllm_predict(model_name, split_file, out_file, max_tokens, temperature, max_model_len, limit)


@app.function(image=vllm_image, gpu="L40S", memory=24576, timeout=1800, volumes=VOLS, secrets=[modal.Secret.from_name("huggingface")])
def _predict_l40s(
    model_name: str,
    split_file: str,
    out_file: str,
    max_tokens: int = 1600,
    temperature: float = 0.0,
    max_model_len: int = 4096,
    limit: int = 0,
) -> dict[str, Any]:
    return _run_vllm_predict(model_name, split_file, out_file, max_tokens, temperature, max_model_len, limit)


# ------------------------------------------------------------------ training
def _tokenize_example(tok: Any, rec: dict[str, Any], max_len: int, is_qwen3: bool) -> dict[str, list[int]] | None:
    """Build exact input_ids and prompt-masked labels (-100) for a single translation pair."""
    msgs = rec["messages"]
    prompt_msgs = msgs[:-1]
    kwargs = {"enable_thinking": False} if is_qwen3 else {}

    prompt_str = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, **kwargs)
    full_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, **kwargs)

    prompt_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    full_ids = tok(full_str, add_special_tokens=False)["input_ids"]

    # Guard: exact BPE prefix alignment (same safety check as lector)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        # Fallback: concatenate directly with eos
        ans_ids = tok(msgs[-1]["content"], add_special_tokens=False)["input_ids"]
        eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
        full_ids = prompt_ids + ans_ids + eos

    if len(full_ids) > max_len:
        return None
    if len(full_ids) <= len(prompt_ids) + 1:
        return None

    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return {"input_ids": full_ids, "labels": labels}


def _make_length_bucketed_batches(
    examples: list[dict[str, list[int]]],
    *,
    max_tokens_per_batch: int = 8192,
    max_seqs_per_batch: int = 16,
    seed: int = 0,
    shuffle_buckets: bool = True,
) -> list[list[dict[str, list[int]]]]:
    """Pack sequences of similar length into dynamic micro-batches (<5% padding waste).

    Unlike naive sequence concatenation, length-bucketed dynamic batching keeps every
    example in its own batch row—avoiding cross-example state bleed in Qwen3.5's
    Gated DeltaNet linear-attention layers while still achieving high GPU utilization.
    """
    rng = random.Random(seed)
    # Sort by length with small jitter so epoch 2 forms fresh pairings
    ordered = sorted(examples, key=lambda x: len(x["input_ids"]) + rng.randint(-16, 16))
    batches: list[list[dict[str, list[int]]]] = []
    cur: list[dict[str, list[int]]] = []
    cur_max = 0
    for ex in ordered:
        L = len(ex["input_ids"])
        new_max = max(cur_max, L)
        if cur and (new_max * (len(cur) + 1) > max_tokens_per_batch or len(cur) >= max_seqs_per_batch):
            batches.append(cur)
            cur = [ex]
            cur_max = L
        else:
            cur.append(ex)
            cur_max = new_max
    if cur:
        batches.append(cur)
    if shuffle_buckets:
        rng.shuffle(batches)
    return batches


def _collate(batch: list[dict[str, list[int]]], pad_id: int) -> dict[str, Any]:
    import torch

    max_len = max(len(x["input_ids"]) for x in batch)
    # Round up to multiple of 8 for Tensor Core alignment
    max_len = ((max_len + 7) // 8) * 8
    input_ids = []
    attention_mask = []
    labels = []
    for x in batch:
        L = len(x["input_ids"])
        pad = max_len - L
        input_ids.append(x["input_ids"] + [pad_id] * pad)
        attention_mask.append([1] * L + [0] * pad)
        labels.append(x["labels"] + [-100] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _run_train(
    model_name: str,
    run_name: str,
    *,
    mode: str = "lora",
    lora_r: int = 32,
    lr: float = 2e-4,
    epochs: float = 1.0,
    max_steps: int = 0,
    max_len: int = 2048,
    max_tokens_per_microbatch: int = 6144,
    grad_accum: int = 4,
    eval_every: int = 25,
    patience: int = 3,
    save_model: bool = True,
    seed: int = 42,
    train_file: str = "/data/train.jsonl",
    val_file: str = "/data/val.jsonl",
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    t0 = time.time()
    is_q3 = _is_qwen3_family(model_name)

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Load model: Qwen3.5 uses AutoModelForImageTextToText or AutoModelForCausalLM depending on class
    load_kwargs = {"dtype": torch.bfloat16, "device_map": "cuda"}
    if _is_qwen35(model_name):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_name, **load_kwargs)
        # Freeze unused vision tower so zero optimizer memory/compute is spent on it
        for n, p in model.named_parameters():
            if "visual" in n or "vision" in n:
                p.requires_grad = False
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if mode == "lora":
        from peft import LoraConfig, get_peft_model

        # Target all text linear projections (attention + MLP + Qwen3.5 linear-attn projections)
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "in_proj_qkv", "in_proj_z", "out_proj",
        ]
        # Keep only module suffixes that actually exist in this architecture
        present = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "visual" not in n}
        targets = [t for t in target_modules if t in present]
        cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.05,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, cfg)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    load_s = time.time() - t0

    # Tokenize train & val (for smoke runs with max_steps > 0, cap tokenization for speed)
    t_tok = time.time()
    raw_train = [json.loads(ln) for ln in Path(train_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    raw_val = [json.loads(ln) for ln in Path(val_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_steps > 0:
        cap_train = min(len(raw_train), max(1500, max_steps * grad_accum * 16))
        random.Random(seed).shuffle(raw_train)
        raw_train = raw_train[:cap_train]
        raw_val = raw_val[:200]

    train_ex = [x for r in raw_train if (x := _tokenize_example(tok, r, max_len, is_q3)) is not None]
    val_ex = [x for r in raw_val if (x := _tokenize_example(tok, r, max_len, is_q3)) is not None]
    tok_s = time.time() - t_tok

    # Measure packing efficiency
    sample_batches = _make_length_bucketed_batches(
        train_ex, max_tokens_per_batch=max_tokens_per_microbatch, seed=seed
    )
    non_pad = sum(len(x["input_ids"]) for b in sample_batches for x in b)
    padded_total = sum(((max(len(x["input_ids"]) for x in b) + 7) // 8) * 8 * len(b) for b in sample_batches)
    pad_waste = 1.0 - (non_pad / max(1, padded_total))

    val_batches = _make_length_bucketed_batches(
        val_ex, max_tokens_per_batch=max_tokens_per_microbatch, seed=0, shuffle_buckets=False
    )

    def _eval_loss() -> float:
        model.eval()
        tot_loss = 0.0
        tot_toks = 0
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for vb in val_batches:
                c = _collate(vb, tok.pad_token_id)
                c = {k: v.cuda(non_blocking=True) for k, v in c.items()}
                out = model(**c)
                n_sup = int((c["labels"] != -100).sum().item())
                tot_loss += float(out.loss.item()) * n_sup
                tot_toks += n_sup
        model.train()
        return tot_loss / max(1, tot_toks)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
        fused=True,
    )

    steps_per_epoch = max(1, len(sample_batches) // grad_accum)
    total_steps = max_steps if max_steps > 0 else max(1, round(steps_per_epoch * epochs))
    warmup = max(2, int(total_steps * 0.05))

    def _lr_scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_scale)

    val0 = _eval_loss()
    best_val = val0
    best_step = 0
    bad_checks = 0
    stopped_early = False
    run_dir = Path("/ckpt") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    def _save_best() -> None:
        if not save_model:
            return
        best_dir = run_dir / "best"
        best_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(best_dir)
        tok.save_pretrained(best_dir)

    log: list[dict[str, Any]] = [{"step": 0, "val_loss": round(val0, 4)}]
    print(
        f"[train] {model_name} ({mode}) | trainable={trainable_params/1e6:.1f}M / {total_params/1e6:.1f}M | "
        f"train={len(train_ex)} ex, val={len(val_ex)} ex | pad_waste={pad_waste*100:.1f}% | "
        f"steps={total_steps} | val0={val0:.4f}",
        flush=True,
    )

    t_train = time.time()
    step = 0
    epoch_idx = 0
    tokens_seen = 0
    sup_tokens_seen = 0
    running_loss = 0.0
    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_in_step = 0

    while step < total_steps:
        batches = _make_length_bucketed_batches(
            train_ex, max_tokens_per_batch=max_tokens_per_microbatch, seed=seed + epoch_idx
        )
        epoch_idx += 1
        for b in batches:
            c = _collate(b, tok.pad_token_id)
            c = {k: v.cuda(non_blocking=True) for k, v in c.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**c)
                loss = out.loss / grad_accum
            loss.backward()
            running_loss += float(out.loss.item())
            tokens_seen += int(c["attention_mask"].sum().item())
            sup_tokens_seen += int((c["labels"] != -100).sum().item())
            micro_in_step += 1

            if micro_in_step == grad_accum:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                avg_loss = running_loss / grad_accum
                running_loss = 0.0
                micro_in_step = 0

                if step % eval_every == 0 or step == total_steps:
                    vl = _eval_loss()
                    elapsed = time.time() - t_train
                    tps = tokens_seen / max(0.01, elapsed)
                    improved = vl < best_val - 1e-4
                    if improved:
                        best_val = vl
                        best_step = step
                        bad_checks = 0
                        _save_best()
                    else:
                        bad_checks += 1
                    entry = {
                        "step": step,
                        "train_loss": round(avg_loss, 4),
                        "val_loss": round(vl, 4),
                        "best_val_loss": round(best_val, 4),
                        "bad_checks": bad_checks,
                        "lr": round(scheduler.get_last_lr()[0], 7),
                        "tok_per_s": round(tps, 1),
                        "elapsed_s": round(elapsed, 1),
                    }
                    log.append(entry)
                    print(
                        f"  step {step:4d}/{total_steps} | train={avg_loss:.4f} val={vl:.4f} "
                        f"(best={best_val:.4f}@{best_step}, bad={bad_checks}/{patience}) | {tps:.0f} tok/s",
                        flush=True,
                    )
                    if patience > 0 and bad_checks >= patience and step < total_steps:
                        stopped_early = True
                        print(f"[early-stop] val_loss did not improve for {bad_checks} consecutive checks; stopping at step {step}.", flush=True)
                        break
                if step >= total_steps:
                    break
        if stopped_early:
            break

    train_s = time.time() - t_train
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)

    summary = {
        "run_name": run_name,
        "model": model_name,
        "mode": mode,
        "lora_r": lora_r if mode == "lora" else 0,
        "gpu": gpu_name,
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "total_params_m": round(total_params / 1e6, 2),
        "train_examples": len(train_ex),
        "val_examples": len(val_ex),
        "pad_waste_pct": round(pad_waste * 100, 2),
        "steps": step,
        "best_step": best_step,
        "stopped_early": stopped_early,
        "patience": patience,
        "tokens_seen": tokens_seen,
        "sup_tokens_seen": sup_tokens_seen,
        "load_s": round(load_s, 1),
        "tok_s": round(tok_s, 1),
        "train_s": round(train_s, 1),
        "tok_per_s": round(tokens_seen / max(0.01, train_s), 1),
        "peak_vram_gb": round(peak_gb, 2),
        "val_loss_start": log[0]["val_loss"],
        "val_loss_best": round(best_val, 4),
        "val_loss_end": log[-1]["val_loss"],
        "log": log,
    }
    (run_dir / "log.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if save_model:
        # Merge & export the best checkpoint (if saved and earlier than final step) or final weights
        out_model = run_dir / "model"
        best_dir = run_dir / "best"
        if mode == "lora" and best_dir.exists() and best_step > 0 and best_step < step:
            from peft import PeftModel
            base_m = model.unload()
            best_peft = PeftModel.from_pretrained(base_m, best_dir)
            merged = best_peft.merge_and_unload()
            merged.save_pretrained(out_model)
        elif mode == "lora":
            merged = model.merge_and_unload()
            merged.save_pretrained(out_model)
        else:
            model.save_pretrained(out_model)
        tok.save_pretrained(out_model)

    ckpt_vol.commit()
    return summary


@app.function(image=train_image, gpu="A100-80GB", memory=32768, timeout=7200, volumes=VOLS, secrets=[modal.Secret.from_name("huggingface")])
def _train_a100(
    model_name: str,
    run_name: str,
    mode: str = "lora",
    lora_r: int = 32,
    lr: float = 2e-4,
    epochs: float = 1.0,
    max_steps: int = 0,
    max_len: int = 2048,
    max_tokens_per_microbatch: int = 6144,
    grad_accum: int = 4,
    eval_every: int = 25,
    patience: int = 3,
    save_model: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    return _run_train(
        model_name,
        run_name,
        mode=mode,
        lora_r=lora_r,
        lr=lr,
        epochs=epochs,
        max_steps=max_steps,
        max_len=max_len,
        max_tokens_per_microbatch=max_tokens_per_microbatch,
        grad_accum=grad_accum,
        eval_every=eval_every,
        patience=patience,
        save_model=save_model,
        seed=seed,
    )


@app.function(image=train_image, gpu="H200", memory=49152, timeout=7200, volumes=VOLS, secrets=[modal.Secret.from_name("huggingface")])
def _train_h200(
    model_name: str,
    run_name: str,
    mode: str = "lora",
    lora_r: int = 32,
    lr: float = 2e-4,
    epochs: float = 1.0,
    max_steps: int = 0,
    max_len: int = 2048,
    max_tokens_per_microbatch: int = 8192,
    grad_accum: int = 4,
    eval_every: int = 25,
    patience: int = 3,
    save_model: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    return _run_train(
        model_name,
        run_name,
        mode=mode,
        lora_r=lora_r,
        lr=lr,
        epochs=epochs,
        max_steps=max_steps,
        max_len=max_len,
        max_tokens_per_microbatch=max_tokens_per_microbatch,
        grad_accum=grad_accum,
        eval_every=eval_every,
        patience=patience,
        save_model=save_model,
        seed=seed,
    )


# ------------------------------------------------------------------ local entrypoints
@app.local_entrypoint()
def upload(data_dir: str = "data") -> None:
    """Upload built dataset JSONL files to the Modal `interpres-data` volume."""
    src = Path(data_dir)
    files = ["train.jsonl", "val.jsonl", "test.jsonl", "test_bench.jsonl", "manifest.json"]
    with data_vol.batch_upload(force=True) as batch:
        for fn in files:
            p = src / fn
            if p.exists():
                print(f"[upload] {p} ({p.stat().st_size / 1e6:.2f} MB) -> /{fn}")
                batch.put_file(str(p), f"/{fn}")
    print("Upload complete.")


@app.local_entrypoint()
def predict(
    model: str = "Qwen/Qwen3.5-4B",
    name: str = "zs-qwen35-4b",
    gpu: str = "auto",
    split: str = "/data/test_bench.jsonl",
    max_tokens: int = 1600,
    temperature: float = 0.0,
    limit: int = 0,
) -> None:
    """Run fast batched vLLM predictions on Modal and download them to runs/<name>.jsonl."""
    if gpu == "auto":
        low = model.lower()
        gpu = "l40s" if any(k in low for k in ("8b", "9b", "12b", "14b")) else "a10"
    out_remote = f"/ckpt/preds/{name}.jsonl"
    fn = _predict_l40s if gpu.lower() == "l40s" else _predict_a10
    res = fn.remote(model, split, out_remote, max_tokens=max_tokens, temperature=temperature, limit=limit)
    print(json.dumps(res, indent=2))

    # Download predictions locally immediately
    local_out = Path("runs") / f"{name}.jsonl"
    local_out.parent.mkdir(parents=True, exist_ok=True)
    raw = b"".join(ckpt_vol.read_file(f"preds/{name}.jsonl"))
    local_out.write_bytes(raw)
    print(f"Saved {local_out} ({len(raw) / 1024:.1f} KB)")


@app.local_entrypoint()
def smoke_train(
    model: str = "Qwen/Qwen3.5-9B",
    name: str = "smoke-qwen35-9b-lora",
    mode: str = "lora",
    gpu: str = "a100",
    lora_r: int = 32,
    lr: float = 2e-4,
    steps: int = 40,
    max_tokens_mb: int = 6144,
    grad_accum: int = 4,
    eval_every: int = 20,
    save_model: bool = False,
) -> None:
    """Short training smoke run to benchmark throughput, VRAM, packing efficiency, and val loss drop."""
    fn = _train_h200 if gpu.lower() == "h200" else _train_a100
    res = fn.remote(
        model,
        name,
        mode=mode,
        lora_r=lora_r,
        lr=lr,
        epochs=1.0,
        max_steps=steps,
        max_tokens_per_microbatch=max_tokens_mb,
        grad_accum=grad_accum,
        eval_every=eval_every,
        save_model=save_model,
    )
    print(json.dumps(res, indent=2))
    out = Path("runs") / f"{name}.log.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out}")


@app.local_entrypoint()
def train(
    model: str = "Qwen/Qwen3.5-9B",
    name: str = "ft1",
    mode: str = "lora",
    gpu: str = "h200",
    lora_r: int = 32,
    lr: float = 1e-4,
    epochs: float = 2.0,
    max_tokens_mb: int = 8192,
    grad_accum: int = 4,
    eval_every: int = 50,
    patience: int = 3,
) -> None:
    """Full fine-tuning run with val-loss early stopping & best-checkpoint merging."""
    fn = _train_h200 if gpu.lower() == "h200" else _train_a100
    res = fn.remote(
        model,
        name,
        mode=mode,
        lora_r=lora_r,
        lr=lr,
        epochs=epochs,
        max_steps=0,
        max_tokens_per_microbatch=max_tokens_mb,
        grad_accum=grad_accum,
        eval_every=eval_every,
        patience=patience,
        save_model=True,
    )
    print(json.dumps(res, indent=2))
    out = Path("runs") / f"{name}.log.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out}")
