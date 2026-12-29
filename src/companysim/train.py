"""Single-GPU BF16 LoRA + Company-Aware GradCache + Matryoshka Trainer for CompanySim-8B.

Supports both Qwen3-Embedding-8B (causal last_token + instruction prefix) and
Nemotron-3-Embed-8B-BF16 (bidirectional mean + query/passage prefixes) cleanly from YAML.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
import yaml

from companysim.dataset import CompanyCollator, CompanyQueryGroupDataset, CompanySuperBatchCollator
from companysim.grad_cache import GradCacheConfig, run_grad_cache_step, run_grad_cache_step_sorted
from companysim.pooling import BACKBONE_PRESETS, PoolingType


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_backbone_and_lora(cfg: dict[str, Any], device: torch.device, resume_adapter: Path | None = None):
    m_cfg = cfg["model"]
    preset_name = m_cfg.get("preset")
    preset = BACKBONE_PRESETS[preset_name] if preset_name else None

    hf_id = m_cfg.get("hf_id") or (preset.hf_id if preset else None)
    revision = m_cfg.get("revision", preset.revision if preset else None)
    pooling: PoolingType = m_cfg.get("pooling") or (preset.pooling if preset else "last_token")
    padding_side = m_cfg.get("padding_side") or (preset.padding_side if preset else "left")
    query_prefix = m_cfg["query_prefix"] if "query_prefix" in m_cfg else (preset.query_prefix if preset else "")
    doc_prefix = m_cfg["doc_prefix"] if "doc_prefix" in m_cfg else (preset.doc_prefix if preset else "")

    kw: dict[str, Any] = {"trust_remote_code": True}
    if revision:
        kw["revision"] = revision
    if m_cfg.get("local_files_only"):
        kw["local_files_only"] = True

    tokenizer = AutoTokenizer.from_pretrained(hf_id, use_fast=True, **kw)
    tokenizer.padding_side = padding_side
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if (device.type == "cuda" and cfg["training"].get("bf16", True)) else torch.float32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    try:
        model = AutoModel.from_pretrained(hf_id, dtype=dtype, attn_implementation="sdpa", **kw)
    except Exception:
        model = AutoModel.from_pretrained(hf_id, dtype=dtype, **kw)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    if cfg["training"].get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    peft_cfg = cfg.get("peft", {})
    if resume_adapter is not None:
        print(f"[resume] Loading trainable LoRA adapter from {resume_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, str(resume_adapter), is_trainable=True)
        model.print_trainable_parameters()
    elif peft_cfg.get("enabled", True):
        targets = list(peft_cfg.get("target_modules") or (preset.lora_targets if preset else ["q_proj", "k_proj", "v_proj", "o_proj"]))
        lora = LoraConfig(
            r=int(peft_cfg.get("r", 16)),
            lora_alpha=int(peft_cfg.get("lora_alpha", 32)),
            lora_dropout=float(peft_cfg.get("lora_dropout", 0.05)),
            bias=str(peft_cfg.get("bias", "none")),
            target_modules=targets,
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        model = get_peft_model(model, lora)
        model.print_trainable_parameters()

    model.to(device)
    return model, tokenizer, pooling, query_prefix, doc_prefix


def save_checkpoint(model, tokenizer, out_dir: Path, step: int, meta: dict[str, Any]) -> None:
    ckpt_dir = out_dir / f"checkpoint-{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    (ckpt_dir / "trainer_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[ckpt] saved -> {ckpt_dir}", flush=True)


def train(
    cfg: dict[str, Any],
    *,
    resume_adapter: Path | None = None,
    start_step: int = 0,
    max_steps_override: int | None = None,
) -> None:
    run_cfg = cfg["run"]
    tr_cfg = cfg["training"]
    gc_raw = cfg["grad_cache"]
    ds_cfg = cfg["dataset"]

    set_seed(int(run_cfg.get("seed", 42)) + int(start_step))
    out_dir = Path(run_cfg["output_dir"]) / run_cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tokenizer, pooling, query_prefix, doc_prefix = load_backbone_and_lora(cfg, device, resume_adapter=resume_adapter)

    allowed_pillars = set(ds_cfg["pillars"]) if ds_cfg.get("pillars") else None
    train_ds = CompanyQueryGroupDataset(
        ds_cfg["train_path"],
        allowed_pillars=allowed_pillars,
        max_negatives=int(ds_cfg.get("max_negatives", 1)),
        pillar_weights=ds_cfg.get("pillar_weights"),
    )
    observed_peers = train_ds.build_observed_peer_index()
    print(
        f"[data] train_groups={len(train_ds):,} | observed_positive_edges={observed_peers.positive_edges:,} | "
        f"pillars={sorted({r.pillar for r in train_ds.rows})}",
        flush=True,
    )

    max_length = int(tr_cfg.get("max_length", 768))
    chunk_size = int(tr_cfg.get("queries_per_chunk", 8))
    super_chunks = int(gc_raw.get("super_batch_chunks", 16))
    eff_q_batch = chunk_size * super_chunks
    use_sorted_mb = bool(gc_raw.get("length_sorted_microbatch", True))
    max_toks_mb = int(gc_raw.get("max_tokens_per_microbatch", 8192))
    max_seqs_mb = int(gc_raw.get("max_seqs_per_microbatch", 64))

    print(
        f"[grad_cache] effective_super_batch={eff_q_batch} queries/step | length_sorted={use_sorted_mb} "
        f"| max_tokens_per_mb={max_toks_mb} | max_seqs_per_mb={max_seqs_mb}",
        flush=True,
    )

    gc_cfg = GradCacheConfig(
        temperature=float(gc_raw.get("temperature", 0.04)),
        super_batch_chunks=super_chunks,
        query_micro_batch_size=int(gc_raw.get("query_micro_batch_size", 8)),
        candidate_micro_batch_size=int(gc_raw.get("candidate_micro_batch_size", 16)),
        max_tokens_per_microbatch=max_toks_mb,
        max_seqs_per_microbatch=max_seqs_mb,
        mask_same_corporate_group=bool(gc_raw.get("mask_same_corporate_group", True)),
        mask_same_text=bool(gc_raw.get("mask_same_text", True)),
        mask_observed_positives=bool(gc_raw.get("mask_observed_positives", True)),
        mask_same_fine_industry=bool(gc_raw.get("mask_same_fine_industry", True)),
        mask_duplicate_candidates=bool(gc_raw.get("mask_duplicate_candidates", True)),
        matryoshka_dims=tuple(int(d) for d in gc_raw.get("matryoshka_dims", [512, 1024, 4096])),
        matryoshka_weights=tuple(float(w) for w in gc_raw.get("matryoshka_weights", [0.2, 0.4, 0.4])),
        margin_mse_coeff=float(gc_raw.get("margin_mse_coeff", 0.0)),
        margin_mse_teacher_scale=float(gc_raw.get("margin_mse_teacher_scale", 0.15)),
    )

    max_steps = int(max_steps_override) if max_steps_override is not None else int(tr_cfg.get("max_steps", 800))
    warmup_steps = int(round(max_steps * float(tr_cfg.get("warmup_ratio", 0.08))))
    lr = float(tr_cfg.get("learning_rate", 1.5e-5))
    wd = float(tr_cfg.get("weight_decay", 0.01))
    grad_clip = float(tr_cfg.get("max_grad_norm", 1.0))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd, betas=(0.9, 0.999), eps=1e-8)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=max_steps)
    for _ in range(int(start_step)):
        scheduler.step()

    log_every = int(tr_cfg.get("log_every_steps", 10))
    save_every = int(tr_cfg.get("save_every_steps", 200))
    log_path = out_dir / "train_log.jsonl"

    model.train()
    step = int(start_step)
    epoch = 0
    nonfinite = 0
    t_start = time.time()

    if use_sorted_mb:
        sb_collator = CompanySuperBatchCollator(query_prefix=query_prefix, doc_prefix=doc_prefix)
    else:
        chunk_collator = CompanyCollator(tokenizer, query_prefix=query_prefix, doc_prefix=doc_prefix, max_length=max_length)

    while step < max_steps:
        epoch += 1
        if use_sorted_mb:
            loader = DataLoader(
                train_ds,
                batch_size=eff_q_batch,
                shuffle=True,
                drop_last=True,
                num_workers=int(tr_cfg.get("num_workers", 0)),
                collate_fn=sb_collator,
            )
            step_iter = ((sb, None) for sb in loader)
        else:
            loader = DataLoader(
                train_ds,
                batch_size=chunk_size,
                shuffle=True,
                drop_last=True,
                num_workers=int(tr_cfg.get("num_workers", 0)),
                collate_fn=chunk_collator,
            )

            def _chunk_gen():
                buf = []
                for ch in loader:
                    buf.append(ch)
                    if len(buf) == super_chunks:
                        yield (None, buf)
                        buf = []

            step_iter = _chunk_gen()

        for sb, chunk_buf in step_iter:
            step += 1
            t_step = time.time()
            optimizer.zero_grad(set_to_none=True)

            if use_sorted_mb:
                res = run_grad_cache_step_sorted(
                    model=model,
                    super_batch=sb,
                    tokenizer=tokenizer,
                    max_length=max_length,
                    config=gc_cfg,
                    observed_peers=observed_peers,
                    pooling=pooling,
                    device=device,
                )
            else:
                res = run_grad_cache_step(
                    model=model,
                    super_batch_chunks=chunk_buf,
                    config=gc_cfg,
                    observed_peers=observed_peers,
                    pooling=pooling,
                    device=device,
                )

            if not res.finite:
                nonfinite += 1
                optimizer.zero_grad(set_to_none=True)
                print(f"[WARN step={step}] non-finite loss/grad (count={nonfinite}), skipping!", flush=True)
                if nonfinite >= int(tr_cfg.get("max_nonfinite_steps", 3)):
                    raise RuntimeError("Exceeded max_nonfinite_steps; aborting training.")
                continue

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip).item())
            optimizer.step()
            scheduler.step()

            step_sec = time.time() - t_step
            rec = {
                "step": step,
                "epoch": epoch,
                "loss": round(res.loss_value, 5),
                "lr": scheduler.get_last_lr()[0],
                "grad_norm": round(grad_norm, 4),
                "step_sec": round(step_sec, 2),
                "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if device.type == "cuda" else 0.0,
                **res.stats,
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

            if step % log_every == 0 or step == start_step + 1 or step == max_steps:
                eta_m = (max_steps - step) * step_sec / 60.0
                ptok = rec.get("padded_tokens_step", 0)
                print(
                    f"[step {step:4d}/{max_steps} | ep={epoch}] loss={rec['loss']:.4f} | "
                    f"pos={rec.get('pos_sim_mean',0):.3f} hneg={rec.get('hardest_neg_sim_mean',0):.3f} | "
                    f"top1={100*rec.get('inbatch_top1_acc',0):5.1f}% | eff_negs={rec.get('mean_effective_negatives',0):.1f} | "
                    f"ptok={ptok:,} | vram={rec['peak_vram_gib']:.1f}G | lr={rec['lr']:.2e} | {step_sec:.1f}s/step | ETA={eta_m:.1f}m",
                    flush=True,
                )

            if save_every > 0 and step % save_every == 0 and step < max_steps:
                save_checkpoint(model, tokenizer, out_dir, step, {"step": step, "epoch": epoch, "loss": rec["loss"], "grad_cache": asdict(gc_cfg)})

            if step >= max_steps:
                break

    save_checkpoint(
        model,
        tokenizer,
        out_dir,
        step,
        {"step": step, "epoch": epoch, "total_wall_min": round((time.time() - t_start) / 60.0, 2), "grad_cache": asdict(gc_cfg)},
    )
    print(f"=== TRAINING COMPLETE: {step} steps in {(time.time()-t_start)/60:.2f} min -> {out_dir} ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume-adapter", type=Path, default=None)
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    train(cfg, resume_adapter=args.resume_adapter, start_step=args.start_step, max_steps_override=args.max_steps)


if __name__ == "__main__":
    main()
