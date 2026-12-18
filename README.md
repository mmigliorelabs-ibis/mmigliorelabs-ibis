<p align="center"><img src="https://mmiglioreibis.com/assets/ibis-emblem.svg" width="96" alt="MMigliore Labs · IBIS"></p>

# Ibis Mini M4 (2,38B) — Architettura Modulare Ricorsiva

> **Ricerca privata in corso.** Questa repository documenta l'architettura **Ibis Mini M4 (2,38B)**.
> Nessun peso è rilasciato pubblicamente al momento.
>
> Ibis Mini M4 è un progetto di ricerca e sviluppo privato attualmente in fase di addestramento. Nessuna data di rilascio pubblico è prevista al momento; i futuri pesi derivati saranno valutati solo dopo il completamento delle fasi di allineamento e verifica di sicurezza.

**MMigliore Labs** · Fortunato Milko Migliore · https://mmiglioreibis.com

## Dati reali certificati

- **Parametri totali:** 2,377 miliardi · **Attivi per token** (generazione testuale): ~0,41 miliardi
- **Memoria certificata:** esecuzione locale su SSD **sotto 1 GB RSS** (picco **906,9 MB**, `ru_maxrss`, checkpoint step 45751)

## Anatomia modulare dei 2,38B

| Modulo architetturale | Parametri | Ruolo funzionale | Stato reale |
|---|---:|---|---|
| Blocchi Core + SparseMoE | 641,5 M | Backbone Mamba-3 SSM (~125 M) + 4 expert per blocco, routing `top_k=2` (~516,6 M) | Attivo (100%) |
| Embedding Vocabolario | 272,5 M | Matrice condivisa (264.768 token), letta via `os.pread` a chunk su SSD | Attivo (100%) |
| Modulo Tool & Agenti | 271,1 M | Tool-call strutturate, parser JSON, recovery multi-step | Attivo + Hook |
| Psiche & WisdomBank | 28,6 M | 256 slot filosofici (Top-K 16), MetaCognitiveReasoner, PersonalityCore | Attivo (Forward) |
| MemoryCore (TTT Titans) | ~6,6 M + slot | 128×64 slot episodici, paging SSD, fast-weight surprise-gated | Attivo (100%) |
| Engram | 6,6 M | Memoria rapida dei pattern ricorrenti e sintattici nel forward pass | Attivo (100%) |
| Vision Encoder | 373,5 M | Immagini/OCR su richiesta, unload immediato dopo la lettura | On-Demand SSD |
| Video & Audio Codecs | 223,8 M | Video 124,5 M (TMRoPE via Psiche) + Audio 99,3 M (lazy) | On-Demand / Lazy |

Ogni sottosistema è separato: si carica solo il ramo linguistico durante ragionamento/coding; gli encoder visivi, video e audio si montano e smontano su richiesta.

## I 6 pilastri computazionali

1. **Backbone Mamba-3 SSM puro (stato O(1), nessuna KV-cache)** — per blocco: `Mamba3ComplexSSM → MemoryCore → LIF → SparseMoE`; stato ricorrente a dimensione costante.
2. **Looping ricorsivo a 3 passaggi & Psiche** — preludio 2 blocchi, nucleo 6 blocchi (2–7) ×3 loop (`eff_loops ≤ 3`), coda 2 blocchi; `loop_embed[k]` + `x += tanh(loop_gate[k])·(x_out − x)` + `cross_pass`; a valle, `PsicheAttiva` sui 256 slot (flag `psiche_in_loop`).
3. **LIF Streaming & sparsità selettiva su SSD** — LIF (Leaky Integrate-and-Fire) + `SparseMoELayer` (`top_k=2` su 4, load-balancing 0.01); `ibis_cpp/` (ram-budget via `pread`) e `ssd_mamba_streaming_runtime.py` caricano un blocco e i soli expert attivi, poi rilasciano la memoria.
4. **TTT Titans & contesto lungo** — fast-weight surprise-gated (`lr=0.15`, `β=0.9`, chunk 2.048 con carry-over); `ttt_context_limit` fino a 1.048.576 token in inferenza, 4.096 in pre-training.
5. **Tool calling epistemico** — `live_web_search`/`live_web_scrape` (anti-SSRF, timeout, pulizia HTML); al token `<tool_call>` (248058) l'hook inietta `<tool_response>`.
6. **Pesi elastici & continual learning offline** (`training/crescita.py`) — `grow_inter`, `split_experts`, `verifica()` con accordo `top-1 ≥ 99%` e rollback; disattivato di default per VRAM.

## Certificazione fisica di memoria (< 1 GB su SSD)

Misurazione con `/usr/bin/time -l` (Maximum Resident Set Size), lettura head vocabolario via `os.pread`:

| Fase misurata | RSS | Picco RSS | Esito vs 1.024 MB |
|---|---:|---:|---|
| Baseline ambiente PyTorch | 182,8 MB | 192,1 MB | OK |
| Init runtime streaming SSD (shard + mmap) | 248,0 MB | 260,1 MB | OK |
| Forward testuale completo, 3 loop Mamba-3 | 836,7 MB | 877,4 MB | OK (−146,6 MB sotto 1.024 MB) |
| Vision Encoder on-demand + unload | 864,8 MB | **906,9 MB** | PASS (−117,1 MB sotto 1.024 MB) |

## Stato della ricerca

Percorso di pre-training ~500.000 step, in corso (oltre il 12%, ~2,76B+ token). **Nessuna data di rilascio pubblico è prevista al momento.** Questa documentazione copre l'architettura e il profilo di memoria misurato, non modelli scaricabili.

---

# Ibis Mini M4 (2.38B) — Recursive Modular Architecture

> **Private research in progress.** This repository documents the **Ibis Mini M4 (2.38B)** architecture.
> No weights are publicly released at the moment.
>
> Ibis Mini M4 is a private research and development project currently in training. No public release date is planned at the moment; future derived weights will be evaluated only after alignment and safety verification are completed.

- **Total parameters:** 2.377 billion · **Active per token** (textual generation): ~0.41 billion
- **Certified memory:** local SSD execution **under 1 GB RSS** (peak **906.9 MB**, `ru_maxrss`, research checkpoint)
- **Core pillars:** Mamba-3 SSM backbone with O(1) state (no growing KV-cache) · 3-pass recursive hybrid pipeline with Psiche · LIF streaming and selective SparseMoE from SSD · TTT Titans up to 1M tokens of configured context · epistemic tool calling · elastic weights (`crescita.py`) off by default.
- Website: https://mmiglioreibis.com · Contact: info@mmiglioreibis.com
