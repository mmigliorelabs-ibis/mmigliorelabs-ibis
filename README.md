<p align="center">
  <img src="assets/logo.png" alt="MMigliore Labs · IBIS Logo" width="148" />
</p>

<h1 align="center">Ibis-Mini-M4 (2.38B)</h1>

<p align="center">
  <strong>1.58-Bit Ternary Hybrid Mamba-3 + Titans TTT + Sparse MoE Foundation Model &amp; Zero-VRAM CPU-Only Engine (<code>ibis.cpp</code>)</strong><br/>
  <em>Independent AI Research by <strong>MMigliore Labs</strong> — Fortunato Milko Migliore</em><br/>
  <a href="https://mmiglioreibis.com">mmiglioreibis.com</a> · DOI: <code>10.5281/zenodo.24781510</code> · <code>info@mmiglioreibis.com</code>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Parameters-2.377B%20Total%20%7C%20~0.41B--1.1B%20Active-0d6efd" alt="Parameters" />
  <img src="https://img.shields.io/badge/Quantization-1.58--Bit%20Ternary%20(TQ2%20%7C%20645%20MiB)-198754" alt="Quantization" />
  <img src="https://img.shields.io/badge/Runtime-0%20GB%20VRAM%20%7C%20%3C1%20GB%20RAM%20RSS-1f4e79" alt="Runtime" />
  <img src="https://img.shields.io/badge/Pre--Training-6.42B%2B%20Tokens%20Live-d97706" alt="Pre-Training" />
</p>

---

## Overview

**Ibis-Mini-M4** is an independent research project investigating how a natively **1.58-bit ternary** hybrid State-Space + Sparse Mixture-of-Experts architecture can deliver strong reasoning, coding, tool-use, and omnimodal capabilities while running **entirely on commodity CPUs with 0 GB VRAM and &lt;1 GB RAM**.

> **Active Research Status:** Pre-training is actively running past **6.42B+ tokens** (`S122477/500000`, `70+` hours uninterrupted zero-error stability). Public open-weight releases and the full technical paper will follow completion of our scaling (`12B → 50B` tokens), alignment, and safety verification milestones.

---

## Modular Architecture (`2.377B` Total Parameters)

```mermaid
flowchart TD
    IN["Input Tokens (264K Vocab) + On-Demand Omnimodal Encoders (Vision / OCR / Audio / Video)"] --> EMB["Shared Embedding (264,768 tokens · SSD pread)"]
    EMB --> CORE["Hybrid Backbone: BitLinear 1.58-bit + Complex Mamba-3 SSM (O(1) state) + Titans TTT + LIF"]
    CORE --> MOE["Sparse MoE Router (top_k=2 / 4 experts) + Engram Fast Memory"]
    MOE --> LOOP["3-Pass Looped Latent Reasoning (ThinkingModule + PsicheAttiva)"]
    LOOP --> HEAD["LM Head (Text / Code / Epistemic Tool-Use) + Omnimodal Decoders"]
    HEAD --> CPP["ibis.cpp C++17 SIMD/LUT Engine · 645.4 MiB TQ2 GGUF · 0 GB VRAM · &lt;1 GB RAM"]
```

| Architectural Module | Parameters | Functional Role | Runtime Mode |
|---|---:|---|---|
| **Core Blocks + SparseMoE** | `641.5 M` | Pure Complex Mamba-3 SSM (`O(1)` state, no KV-cache) + 4 experts/block (`top_k=2`) | Active (100%) |
| **Shared Vocabulary Embedding** | `272.5 M` | `264,768`-token unified multilingual + code vocab, streamed via `os.pread` | Active (SSD chunked) |
| **Tool & Agent Module** | `271.1 M` | Structured `<tool_call>` JSON parsing & multi-step epistemic verification | Active + Hook |
| **Psiche & ThinkingModule** | `28.6 M` | 3-pass looped latent reasoning (`<think>`) + 256-slot metacognitive router | Active (Forward) |
| **MemoryCore (Titans TTT)** | `~6.6 M` | Surprise-gated fast weights (`lr=0.15`, `β=0.9`), up to `1M` configured context | Active (100%) |
| **Engram** | `6.6 M` | Fast syntactic & recurring-pattern memory in forward pass | Active (100%) |
| **Vision & OCR Encoder** | `373.5 M` | Image/OCR processing mounted on demand and immediately unloaded | On-Demand SSD |
| **Video & Audio Codecs** | `223.8 M` | Video (`124.5 M`, TMRoPE) + Audio (`99.3 M`, lazy) | On-Demand / Lazy |

---

## Verified Live Benchmarks & Physical Memory Certification

All figures below are directly measured on our live pre-training cluster and consumer CPU inference harness:

| Metric | Measured Value | Verification Method |
|---|---|---|
| **Pre-Training Progress** | `6.42B+` tokens (`S122477/500000`) | Continuous run on `2× RTX PRO 6000 (96GB)`, `70+ h` zero-error uptime |
| **Training Throughput** | `9.5K – 11.2K tok/s` | `seq_len = 4096` (expanding to `8192` in Phase 3) |
| **Certified Dataset Pool** | `506` curated JSONL shards | Tokenizer-verified, entropy-filtered, globally SHA-256 deduplicated |
| **Exported GGUF Size (TQ2 1.58-bit)** | **`645.4 MiB`** | Full backbone + `ThinkingModule` via `export_ibis_gguf.py` |
| **PyTorch SSD Streaming Peak RSS** | **`906.9 MB`** | `/usr/bin/time -l` (`ru_maxrss`), full 3-loop + on-demand Vision (`<1,024 MB`) |
| **`ibis.cpp` CPU-Only Runtime** | **`< 1.0 GB RAM` / `0 GB VRAM`** | Standalone C++17 BitNet TL1/TL2 SIMD LUT engine (macOS / Linux / Windows) |
| **`ibis.cpp` CPU-Only Throughput** | **`12 – 22 tok/s`** | Commodity CPU execution, zero GPU acceleration |
| **PyTorch ↔ `ibis.cpp` Logit Parity** | **`0.99999` (T=1) / `0.99632` (T=18)** | Cosine similarity on `S113251` checkpoint, 1:1 identical greedy decoding |

---

## Research Roadmap

| Phase | Token Target | Measurable Milestones | Status |
|---|---|---|---|
| **Phase 1 — Baseline** | `0 → 12B` | `4K` context pre-training, MoE stability, `ibis.cpp` 1:1 parity (`>0.996`), avg CE `<1.90` | **In Progress (`6.42B+`)** |
| **Phase 2 — Scaling & Reasoning** | `12B → 35B` | Multi-domain curriculum (coding, math, tool-use, multilingual, omnimodal), avg CE `<1.55`, HumanEval `>=35%`, GSM8K `>=45%` | **Planned** |
| **Phase 3 — 8K Context & Polish** | `35B → 50B` | Context extension `4096 → 8192`, omnimodal annealing, HumanEval `>=45%`, GSM8K `>=55%`, MMLU `>=50%` | **Planned** |
| **Phase 4 — Open Release** | `50B` | Technical paper / arXiv preprint, open-source `ibis.cpp` + GGUF exporter, safety-aligned public open-weight release on Hugging Face | **Planned** |

---

<details>
<summary><strong>Sintesi in Italiano — Ibis-Mini-M4 (2,38B)</strong></summary>

- **Architettura:** Backbone ibrido ternario nativo a `1.58 bit` (`BitLinear` TQ2) con `Complex Mamba-3 SSM` (stato `O(1)`, senza KV-cache), memoria `Titans TTT`, `SparseMoE` (`top_k=2` su 4), ragionamento latente ricorsivo a 3 passaggi (`ThinkingModule` + `PsicheAttiva`) ed encoder omnimodali (`Vision/OCR/Audio/Video`) caricati on-demand da SSD.
- **Esecuzione locale 0 VRAM:** `ibis.cpp` (C++17 SIMD/LUT) esegue il checkpoint TQ2 da `645,4 MiB` solo su CPU consumer (`12–22 tok/s`, `<1 GB RAM RSS`, `0 GB VRAM`), con parità verificata 1:1 rispetto a PyTorch (`0.99999` T=1 / `0.99632` T=18).
- **Stato:** Pre-training attivo oltre `6,42 miliardi` di token (`S122477/500000`, `70+` ore senza errori, `506` shard certificati). Rilascio pubblico previsto dopo il completamento della scala `12B → 50B`, allineamento e verifiche di sicurezza.

</details>
