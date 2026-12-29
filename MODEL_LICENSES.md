# Licensing and Data Reuse Notes

CompanySim separates code, model adapter weights, factual metadata/edge lists, and upstream data sources so every artifact respects its governing license and reuse terms.

| Artifact | Base / Source | License / Reuse Terms |
| :--- | :--- | :--- |
| Training, evaluation, and scoring code (`src/`, `scripts/`, `configs/`, `tests/`) | Original implementation | Apache License 2.0 |
| `CompanySim-Qwen` LoRA adapter weights | `Qwen/Qwen3-Embedding-8B` | Apache License 2.0 |
| `CompanySim` LoRA adapter weights | `nvidia/Nemotron-3-Embed-8B-BF16` (rev `13f9e0c9...`) | OpenMDW License Agreement, v1.1 (OpenMDW-1.1) |
| Frozen split manifest & factual SEC CIK edge lists (`manifests/`) | SEC EDGAR filings (10-K, DEF 14A, DEFM14A, SC 14D-9, PREM14A) | Factual CIK links, accession IDs, and numerical facts extracted from public SEC EDGAR disclosures; full corporate filing narratives remain subject to issuer copyright and are fetched locally via SEC fair-access scripts rather than redistributed |
| GLEIF Golden Copy Level 1 & 2 | Global Legal Entity Identifier Foundation | CC0 1.0 |
| ExioNAICS | `Yvnminc/ExioNAICS` | Apache License 2.0 |
| Wikidata & Wikipedia (DE/EN) | Wikimedia Foundation | CC0 1.0 / CC BY-SA 4.0 |
| German Handelsregister business-purpose texts & NACE-4 labels | Public statutory disclosures + LLM NACE-4 annotation | Business-purpose texts (`Unternehmensgegenstand`) come from public German Handelsregister disclosures (not redistributed; supplied locally via `HANDELSREGISTER_CSV`); 99.8% of 4-digit NACE labels in the processed benchmark are model-annotated (`gpt-6-luna`, `gpt-5.4-nano-2026-03-17`, and deterministic WZ 2008 rules) |
| Hoberg and Phillips `TNIC-3` / `ETNIC-3` | Hoberg-Phillips Data Library | Academic research data (downloaded directly via script, not redistributed) |
| Yahoo Finance monthly returns | Yahoo Finance Chart API | Public vendor API (fetched via script for research reproduction, not redistributed) |
| FinMTEB, IndustryBench, S&P 500 GICS | Respective open releases | Respective upstream terms (downloaded directly via script) |
| DBAG & INDUS portfolio descriptions | Public investor-relations pages | Corporate investor-relations disclosures (fetched locally via script, not redistributed) |
| OpenAI `text-embedding-3-small` / `large`, `GPT-4.1`, `GPT-4.1-mini` | OpenAI API | Commercial API terms (evaluated via script with user-provided `OPENAI_API_KEY`; embeddings not redistributed) |

## Notes on Redistribution and Model Licensing

- We do not redistribute third-party copyrighted filing narratives, vendor market series (Yahoo Finance), Hoberg-Phillips networks, or scraped corporate investor-relations texts. Scripts in `scripts/` rebuild benchmark inputs directly from upstream endpoints under each source's access terms.
- For commercial deployments requiring standard Apache-2.0 terms, use `CompanySim-Qwen` (Apache 2.0). For maximum retrieval and capital-market accuracy under the **OpenMDW-1.1** license governing `nvidia/Nemotron-3-Embed-8B-BF16` (built on Apache-2.0 `Ministral-3-8B-Instruct-2512`), use `CompanySim` and retain the upstream OpenMDW-1.1 license and attribution notices.
