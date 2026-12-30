# CRRC v7 — Cache-Resident Recursive Co-Processor for Frozen LLMs

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Transparency & AI Authorship Disclosure**
> Almost all of the research in this repository—theoretical formulation, mathematical derivations, PyTorch implementation, two rounds of peer-review forensic audits, experimental design, and the final technical report—was conducted using **Gemini Neon**. My own direct contribution was minimal (high-level direction, running the scripts on a local RTX 3060 12GB, and publishing all materials openly under the MIT License for anyone to inspect, reproduce, or build upon).

## Overview

**CRRC v7 (Cache-Resident Recursive Co-Processor)** attaches a `0.51M`-parameter 1.58-bit ternary QAT (`{-1, 0, +1}`) recurrent core to Layer 20 (`L20`) of a **100% frozen** `Qwen2.5-1.5B-Instruct` backbone (zero bits of the base LLM modified) to perform **0-CoT, parser-less multi-step state tracking**.

During inference, the `0.51M` 1.58-bit QAT core is served in BF16 (`1.02 MB`), fitting entirely inside an NVIDIA RTX 3060's `2.25 MB` L2 cache (`Core% = 0.8–1.6%` at `B = 16`). Controlled CUDA-Event profiling confirms that practical end-to-end speedup (`4.25x–6.13x`) comes primarily from **eliminating autoregressive Chain-of-Thought (CoT) decoding tokens**, while L2 residency keeps co-processor overhead negligible.

## Key 3-Seed Results (Stage 6c, RTX 3060 12GB)

Evaluated on a 4-slot non-commutative workflow state machine (`MODE(4) × AUTH(3) × CACHE(3) × ALERT(3) = 108` states, coupled transitions, 20% No-Op distractor logs) across 3 independent training seeds (`42, 102, 202`), trained only on `K ∈ {2, 3, 4, 5}` (Set A) with `logits_to_keep=1`:

| Benchmark Condition | Regex + Python FSM | Concise-CoT SFT LoRA (1.09M) | 0-CoT CRRC L20 (0.51M, BF16) | CRRC Latency `[Pre/Core/Dec]` | Speedup vs. SFT |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **ID (`K=4, B=16`)** | 100.0% | 93.8±1.1% (92.3 ms) | **100.0±0.0%** (100.0% slot) | 20.6 ms `[10.8 / 0.2 / 9.5]` | **4.49x** |
| **ID (`K=4, B=1`)** | 100.0% | 90.6±0.0% (1079.8 ms) | **100.0±0.0%** (100.0% slot) | 176.2 ms `[44.0 / 5.5 / 126.7]` | **6.13x** |
| **OOD (`K=8, B=16`)** | 100.0% | 50.5±1.0% (127.9 ms) | **99.5±0.7%** (99.9% slot) | 27.0 ms `[17.2 / 0.3 / 9.5]` | **4.74x** |
| **Ultra OOD (`K=16`)** | 100.0% | 21.1±3.4% (200.1 ms) | **98.2±1.0%** (99.5% slot) | 39.0 ms `[28.3 / 0.6 / 10.1]` | **5.13x** |
| **Extreme OOD (`K=32`)** | 100.0% | 13.5±1.9% (372.1 ms) | **99.0±0.7%** (99.7% slot) | 62.3 ms `[52.7 / 1.0 / 8.6]` | **5.97x** |
| **Set B (Unseen API, `K=6`)** | 2.3% | 44.3±3.0% (106.9 ms) | **95.3±1.1%** (98.8% slot) | 25.2 ms `[14.2 / 0.3 / 10.7]` | **4.25x** |
| **Set C (Pure NL, 0-KW, `K=6`)** | 2.7% | 3.9±1.7% (106.9 ms) | **45.6±4.2%** (83.5% slot) | 23.7 ms `[13.8 / 0.3 / 9.6]` | **4.51x** |

### Forensic Profiling Highlight
An earlier draft (`v6`) suffered an anomalous latency spike at `K=32` (`353.6 ms`). A controlled A/B forensic audit traced it to a missing `logits_to_keep=1` argument on the `base_model(...)` prefill call—causing `Qwen2.5`'s `151,936`-vocab LM head to materialize `~2.65 GB` of unused logits and trigger VRAM paging (`7.01 GB`). Enabling `logits_to_keep=1` reduced `K=32` peak VRAM from `7.01 GB` to **`3.69 GB` (`-3.33 GB`)** and restored latency to **`62.3 ms` (`5.97x`)**.

## Honest Scope & Limitations

This project explicitly documents what CRRC **cannot** or **should not** replace:

1. **Structured Schemas (Use Deterministic Code)**: When inputs follow fixed JSON/API schemas (Set A), a 20-line Regex + Python FSM achieves `100.0%` in `0.06–0.78 ms` and is strictly superior. CRRC's verified niche is **unstructured natural-language / heterogeneous log streams** where deterministic parsers break.
2. **Implicit Free-Chat Routing Fails on Structural Hard Negatives**: Although the `0.098M` L20 binary skip-gate router achieved `0.0% FPR (0/80)` and `ΔPPL = +0.0000` on disjoint general text and MMLU-style `"Answer:"` prompts, live interactive testing (`crrc_interactive_demo_v2.py`) revealed a false positive (`p = 0.960`) on a multi-sentence river-crossing logic puzzle. CRRC should therefore be deployed via **explicit pipeline invocation**, not implicit free-chat routing.
3. **Open-Ended Math is Out of Scope**: On official GSM8K (`N=256`, Stage 3b), 0-CoT CRRC (`10.5%`) and 0-CoT LoRA (`11.3%`) do not replace Full-CoT (`52.3%`).
4. **Zero-Keyword Pure NL Gap (Set C)**: Trained solely on Set A, per-slot accuracy on zero-keyword natural language reaches `83.5%`, which compounds to `45.6%` exact match across 4 joint slots (`0.835^4 ≈ 48.6%`). Broader multi-domain paraphrase training is needed to push Set C past `90%+`.

## Repository Contents

| File | Description | Est. Runtime (RTX 3060) |
| :--- | :--- | :--- |
| `CRRC_v7_Final_Report.pdf` | Final peer-review audited technical report (Korean, Stage 0.5–6c) | — |
| `crrc_research_chronicle_and_release_guide.md` | Full chronological research log & reproduction guide (Korean) | — |
| `crrc_stage6c_profiled_3seed.py` | **[Main]** 3-seed benchmark (`K=4..32`, Set B, Set C), Regex+FSM baseline, `logits_to_keep=1` forensic A/B & CUDA-Event profiling | ~9–11 min |
| `crrc_stage5b_deep_tap_and_hard_router.py` | `L14 / L20 / L22 / Multi` semantic tap ablation + suffix-free MMLU `"Answer:"` binary router audit | ~6–8 min |
| `crrc_stage3_final_confirm.py` | 3-seed Single 1.58b (`0.51M`) vs. Split 1.58b (`0.85M`) arithmetic tracking & W1.58A4 robustness | ~7–9 min |
| `crrc_v41_audit.py` | Dynamical bifurcation audit (`β: 2.0 → 1.5` noise drop, 1-step Jacobian SVD vs. multi-step contraction) | ~4–5 min |
| `crrc_interactive_demo_v2.py` | Interactive CLI arena (Set B speedrun + live reproduction of the river-crossing router false positive) | ~3 min train, then live |

## Quick Start

Tested on **Python 3.12**, **PyTorch (CUDA 12.x)**, and a single **NVIDIA GeForce RTX 3060 12GB** (`Qwen/Qwen2.5-1.5B-Instruct` downloads automatically from Hugging Face).

```bash
pip install -r requirements.txt

# 1. Main 3-seed parser-less benchmark & forensic profiling (Table 2 & Figure 1)
python crrc_stage6c_profiled_3seed.py

# 2. L20 deep semantic tap ablation & suffix-free router audit (Table 1, Section 2.3)
python crrc_stage5b_deep_tap_and_hard_router.py

# 3. Single vs. Split 1.58b 3-seed confirmation (Section 2.2)
python crrc_stage3_final_confirm.py

# 4. Bifurcation & Jacobian contraction audit (Section 2.1)
python crrc_v41_audit.py

# 5. Interactive live arena demo
python crrc_interactive_demo_v2.py
```

## License

Released under the [MIT License](LICENSE). Free to use, modify, reproduce, and critique.
