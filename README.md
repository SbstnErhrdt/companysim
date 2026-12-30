# CompanySim: Beyond Industry Taxonomies with Open Embeddings for Comparable-Company Retrieval

[![arXiv](https://img.shields.io/badge/arXiv-2612.46667-b31b1b.svg)](https://arxiv.org/abs/2612.46667)
[![Hugging Face CompanySim](https://img.shields.io/badge/%F0%9F%A4%97%20Model-CompanySim-blue)](https://huggingface.co/SbstnErhrdt/CompanySim)
[![Hugging Face CompanySim-Qwen](https://img.shields.io/badge/%F0%9F%A4%97%20Apache--2.0-CompanySim--Qwen-teal)](https://huggingface.co/SbstnErhrdt/CompanySim-Qwen)
[![Release](https://img.shields.io/badge/Release-v1.0.0-0A7E8C.svg)](https://github.com/SbstnErhrdt/companysim/releases/tag/v1.0.0)
[![License](https://img.shields.io/badge/Code%20License-Apache%202.0-green.svg)](LICENSE)

Official open-data code, split manifests, SEC edge lists, and verification results for the paper **"CompanySim: Beyond Industry Taxonomies with Open Embeddings for Comparable-Company Retrieval"** ([arXiv:2612.46667](https://arxiv.org/abs/2612.46667), Sebastian Erhardt, December 2026).

CompanySim adapts open 8B-parameter embedding models (`Nemotron-3-Embed-8B-BF16` and `Qwen3-Embedding-8B`) to comparable-company retrieval using only public disclosures and open registries, combining six public supervision signals with Matryoshka Representation Learning (512d / 1,024d / 4,096d) and three-pass GradCache.

## Released Models

| Model | Backbone | Pooling / Attention | Adapter Size | License |
| :--- | :--- | :--- | :---: | :--- |
| **[`SbstnErhrdt/CompanySim`](https://huggingface.co/SbstnErhrdt/CompanySim)** (primary) | `nvidia/Nemotron-3-Embed-8B-BF16` | FP32 mean, bidirectional | 58 MB (14.5M LoRA params) | OpenMDW-1.1 |
| **[`SbstnErhrdt/CompanySim-Qwen`](https://huggingface.co/SbstnErhrdt/CompanySim-Qwen)** (Apache-2.0) | `Qwen/Qwen3-Embedding-8B` | FP32 last-token, causal | 61 MB (15.3M LoRA params) | Apache 2.0 |

See [`MODEL_LICENSES.md`](MODEL_LICENSES.md) for the complete license and upstream dataset reuse matrix.

## Headline Results (1,024d, Unified Deterministic Pipeline)

| Benchmark | `ETNIC-3` | `OpenAI-3-L` | `Base-N` | `TaxoOnly-N` | `CompanySim-Qwen` | `CompanySim-Pre2021` | `CompanySim` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SEC Comp. Peers NDCG@10 (N=356) | --- | 18.6 | 21.9 | 19.8 | 32.8 | 34.7 | **35.5** |
| Cross-SIC Comp. Peers NDCG@10 (N=335) | --- | 10.5 | 12.1 | 9.9 | 19.1 | 20.5 | **21.5** |
| Masked DE-to-US Peers (dedup., N=116) | --- | 17.3 | 15.7 | 13.9 | 22.5 | 27.8 | **28.3** |
| FF5 Return Comovement 24m / 60m (N=293) | 16.8 / 16.7 | 15.9 / 15.5 | 16.2 / 16.1 | 15.8 / 15.4 | 19.1 / 18.8 | **19.7 / 18.9** | **19.7** / 18.8 |
| Held-Out EV/Sales R2_OOS (N=227) | 42.7 | 39.7 | 42.4 | 49.6 | 53.5 | 52.2 | **53.6** |
| Text + Fundamentals EV/Sales R2_OOS (MdAPE) | 54.3 (57.8) | 53.7 (58.8) | --- | --- | --- | --- | **58.9 (53.5)** |
| M&A Fairness Opinions (N=120 / Aud. Non-SPAC 96) | 21.2 / 24.2 | 19.0 / 22.2 | 20.5 / 23.7 | 21.5 / 25.1 | **30.4 / 35.6** | 28.6 / 33.3 | 28.3 / 33.1 |
| Form 13F Co-Holdings Full / <=250 (N=398) | 50.7 / 25.2 | 49.6 / 23.4 | 52.4 / 25.7 | 48.4 / 23.3 | 55.8 / 29.5 | 56.4 / 29.9 | **56.7 / 30.3** |
| Verified 2021-2025 US First-Time IPOs (N=108) | 0% cov. | 15.6 | 17.2 | 17.4 | **26.6** | 25.9 | 26.2 |
| DBAG & INDUS Sector-Mapped P@5 (N=73) | 0% cov. | 66.0 | 61.9 | 75.6 | 71.8 | 74.5 | **75.9** |
| DBAG & INDUS Blinded 4-Criterion Rubric (N=77, 1-5) | 0% cov. | 3.20 | 2.78 | --- | 3.35 | --- | **3.49** |

## Quick Start (Inference with `CompanySim`)

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel

base_id = "nvidia/Nemotron-3-Embed-8B-BF16"
adapter_dir = "SbstnErhrdt/CompanySim"  # Hugging Face LoRA adapter

tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
tokenizer.padding_side = "right"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base = AutoModel.from_pretrained(
    base_id, dtype=torch.bfloat16, trust_remote_code=True, device_map="auto"
)
model = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload().eval()

@torch.inference_mode()
def encode(texts: list[str], prefix: str = "query: ", dim: int = 1024) -> torch.Tensor:
    batch = [prefix + t for t in texts]
    enc = tokenizer(batch, padding=True, truncation=True, max_length=1024, return_tensors="pt").to(model.device)
    hidden = model(**enc).last_hidden_state.float()  # FP32 pooling avoids BF16 drift
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
    return F.normalize(pooled[:, :dim], p=2, dim=1)  # Matryoshka dims: 512, 1024, or 4096

q = encode(["Ambulante Dialyse- und Nierenzentren in Deutschland."], prefix="query: ", dim=1024)
d = encode(["DaVita Inc. provides kidney dialysis services across the United States."], prefix="passage: ", dim=1024)
print("Cosine similarity:", float(q @ d.T))
```

## Repository Layout

- `paper/`: Reproducible LaTeX manuscript (`main.tex`, `references.bib`, and all 8 vector PDF figures for [arXiv:2612.46667](https://arxiv.org/abs/2612.46667)).
- `examples/`: Standalone inference script (`encode_companies.py`) for `SbstnErhrdt/CompanySim` and `SbstnErhrdt/CompanySim-Qwen`.
- `src/companysim/`: Core library (`train.py`, `grad_cache.py`, `dataset.py`, `pooling.py`).
- `configs/`: Training configurations for `CompanySim`, `CompanySim-Qwen`, `CompanySim-Pre2021`, `TaxoOnly-Q`, `TaxoOnly-Q-RandNeg`, `TaxoOnly-N`, and `CompanySim-NoTaxo`.
- `tests/`: Unit tests verifying exact gradient equivalence of three-pass GradCache (`pytest`).
- `manifests/`:
  - `split_manifest.json`: Frozen split sizes and SHA-256 checksums for all benchmark parquets.
  - `eval_def14a_edges.parquet`: 45,337 SEC DEF 14A compensation peer links.
  - `defm14a_fairness_opinions.parquet`, `defm14a_fairness_opinion_edges.parquet`, and `defm14a_test120_dual_audit.parquet`: 849 SEC M&A fairness opinions plus the complete 120-target independent GPT-4.1 dual-audit.
- `results/`: Full JSON audit trail backing every table, figure, and statistical test in the paper, including `stage2_c7_unified_master.json`, `stage2_c2_ma120_dual_audit.json`, `stage2_c4_complete_table.json`, `stage2_c5_deep_finance.json`, `stage2_c6_dach_pe_blind_eval.json`, and `stage2_external_and_val.json`.
- `scripts/`: Public data acquisition (`00`--`10`), evaluation (`11`--`29`), private-equity benchmarks (`30a`--`34`), OpenAI API baseline (`36a`--`36b`), Stage-2 temporal/causal/dual-audit/econometric/unified scoring scripts (`37`--`46`), and vector figure generation (`palette.py`, `build_paper_assets.py`).

## Installation and Verification

```bash
pip install -e .
pytest tests/test_grad_cache.py
```

### Environment Variables for Reproduction Scripts

All pipeline scripts read local paths and endpoints from environment variables with portable defaults:

- `COMPANYSIM_ROOT`: Repository root (default `.`).
- `COMPANYSIM_DATA_ROOT`: Storage directory for downloaded corpora and caches (default `.`).
- `SEC_USER_AGENT`: Required by SEC EDGAR fair-access policy (e.g. `"YourName your-email@domain.org"`).
- `GEMMA_API_BASE`: OpenAI-compatible local endpoint for `Gemma-4-26B-A4B-it` canonicalization / extraction (default `http://localhost:8084`).
- `HANDELSREGISTER_CSV`: Path to public statutory German Handelsregister CSV for Pillar 6 (`scripts/09_build_eu_de_corpus.py`).
- `OPENAI_API_KEY`: Optional API key for reproducing the OpenAI embedding baseline, M&A GPT-4.1 dual-audit, and blinded 4-criterion evaluation.

### Training Commands

```bash
# Primary model (CompanySim, ~6.2 hours on 1x A100-80GB)
python -m companysim.train --config configs/train_nemotron3_8b_flagship_mrl.yaml

# Pre-2021 peer-label replication (CompanySim-Pre2021)
python -m companysim.train --config configs/stage2_companysim_nemotron_pre2021.yaml

# Apache-2.0 variant (CompanySim-Qwen, ~4.1 hours on 1x A100-80GB)
python -m companysim.train --config configs/train_qwen3_8b_flagship_mrl.yaml

# Causal Taxonomy Trap & Pareto ablations
python -m companysim.train --config configs/stage2_taxonly_nemotron_600.yaml
python -m companysim.train --config configs/stage2_notax_nemotron_600.yaml
python -m companysim.train --config configs/stage2_taxonly_qwen3_randneg_600.yaml
```

## Citation

```bibtex
@misc{erhardt2026companysim,
  title         = {CompanySim: Beyond Industry Taxonomies with Open Embeddings for Comparable-Company Retrieval},
  author        = {Erhardt, Sebastian},
  year          = {2026},
  eprint        = {2612.46667},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR},
  url           = {https://arxiv.org/abs/2612.46667}
}
```
