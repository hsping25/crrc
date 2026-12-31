# CRRC v8 — Cache-Resident Recursive Co-Processor & Two-Plane CRRC-LRW

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Status: 3-Seed 5/5 ALL-PASS](https://img.shields.io/badge/Stage%207h%203--Seed-5%2F5%20ALL--PASS-brightgreen.svg)](#2-stage-7h-3-seed-confirmation-seeds42-102-202-rtx-3060-12gb--two-plane-crrc-lrw)

> **TL;DR:** Attach a **`0.513M` (`0.98 MB` BF16) 1.58-bit ternary recursive co-processor** and a **`43.5 KB`/domain 0-backprop LRW v1.3 online memory** to a **100% frozen** pretrained LLM (`Qwen2.5-1.5B`, `Qwen2.5-7B`, or Llama-family `SmolLM2-1.7B`). Tracks non-commutative multi-step state in **0-CoT tokens** across **`K=128` (25.6× train length)** and onboards brand-new unseen domains in **`< 1s` with zero gradient updates and `+0.00%p` base forgetting** (3-seed `5/5 ALL-PASS`).

> **Full AI Attribution Disclosure:** Almost all hypotheses, math, code, falsification audits, and reports in this repository were developed using **Gemini Neon**, with independent external GPU audit and Round 3C breakthroughs contributed by **Joe (`THiiiRD-v1`, Oneiros)**. Human direction, local RTX 3060 12GB verification, and open-sourcing by **Hayden (`hsping25`)**. MIT License.

---

## Key Verified Results

### 1. External GPU Audit (Oneiros, NVIDIA L4 24GB / A100 40GB) — v8 Baseline
| Audit Item / Backbone | Setup / Fix | Accuracy (EM / Slot) | Overhead / VRAM |
| :--- | :--- | :--- | :--- |
| **True BF16 Serving** (`Qwen2.5-1.5B`) | Fixed `fp32 (1.96 MB)` → `bf16 (0.98 MB)` | **0.0% loss** across 5 benchmarks | Core `0.513M` (`0.98 MB`) |
| **Noisy Blind Logs** (`Set B Messy`) | Abbr/ver regex + `MAX_SENT_TOKS=36` | `70.8%` → **`97.4%`** (`+26.6%p`) | 0% oracle `span_idx` |
| **0-Keyword Pure NL** (`Qwen2.5-1.5B`) | `SetA_NL_ProcPrefix` (3-seed) | **`90.9±2.2%`** (`97.7%` slot) | 0-CoT single pass |
| **Frozen 7B Scaling** (`Qwen2.5-7B`) | `Set C` (0-keyword pure NL) | **`82.0%`** (up from `26.6%`) | Core `0.20 ms` (`0.91%`) |
| **Extreme Horizon** (`K=128`, 25.6×) | `Qwen2.5-1.5B` (`K ≤ 5` train) | **`96.9%`** EM | Peak VRAM `4.3 GB` |
| **Llama-Family Port** (`SmolLM2-1.7B`) | Unmodified port to non-Qwen model | `Set C` **`89.5%`**, `K=128` **`98.4–100%`** | Peak VRAM `8.8 GB` |

*Transparent Parameter Accounting (`Qwen2.5-1.5B`):* `Reader 0.140M` + `Recurrent Ternary Core 0.513M (0.98 MB BF16, L2-resident)` + `Bridge+SlotEmb 1.215M` = `1.869M` total.

### 2. Stage 7h 3-Seed Confirmation (`seeds=[42, 102, 202]`, RTX 3060 12GB) — Two-Plane CRRC-LRW
Unseen domains (`Reactor`, `Escrow`) share **0% lexical overlap** with Base and are onboarded via **1-shot per event (0-backprop, `< 1s`)** using Sink-Free Whitened `L20` + Slot-0 (`W₀=I`) 48-prototype competitive routing + sharpness guard (`z₁ ≥ 2.0`).

| Benchmark / Arm | Joint EM (%) | Slot Acc (%) | Fire (%) | Core+LRW (%) | No-Op FPR (%) | Gain vs. Closed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base** (`K=8`, No LRW) | `100.0±0.0` | `100.0±0.0` | `0.0` | `1.80` | `0.0` | Baseline |
| **Base** (`K=8`, +Multi 24-Slot) | **`100.0±0.0`** | `100.0±0.0` | `0.0` | `1.69` | `0.0` | **`+0.00%p` (0% forget)** |
| **Reactor** (`K=8`, Closed Only) | `34.1±3.3` | `74.0±1.8` | `0.0` | `1.54` | `8.1` | Baseline |
| **Reactor** (`K=8`, Multi 24-Slot) | **`91.1±1.5`** | **`97.2±0.4`** | `87.3` | `2.01` | `6.1` | **`+57.0%p`** |
| **Reactor** (`K=32`, Multi 24-Slot) | **`68.2±9.7`** | `88.2±3.6` | `84.8` | **`1.90`** | **`4.4`** | **`+33.3%p`** |
| **Escrow** (`K=8`, Closed Only) | `49.5±10.8` | `82.3±5.5` | `0.0` | `1.76` | `0.0` | Baseline |
| **Escrow** (`K=8`, Multi 24-Slot) | **`94.5±0.6`** | **`98.5±0.3`** | `91.3` | `2.03` | **`0.0`** | **`+45.1%p` (18× lower std)** |
| **Escrow** (`K=32`, Multi 24-Slot) | **`78.1±9.6`** | `93.2±3.4` | `76.6` | **`1.46`** | **`0.0`** | **`+35.4%p`** |

*Falsification Audit Log (Stage 7a–7g):* Full experiment scripts preserve three resolved geometric traps: (1) LRW Verified Gate (`0.25`) blocking `321` valid orthogonal state flips (`9.0%` vs `100.0%` EM), (2) frozen `L20` **`170.5×` Token-0 Attention Sink** (`11,967.6` vs `70.2`), and (3) `K`-depth cosine dilution & cross-domain semantic peaking.

---

## Repository Structure
```text
crrc/
├── README.md                                          # Project overview & verified results
├── LICENSE                                            # MIT License
├── requirements.txt                                   # Python dependencies
├── crrc_v8_live_playground.py                         # Interactive CLI playground (caches ckpt ~85s -> ~2s boot)
├── experiments/
│   ├── crrc_stage6c_profiled_3seed.py                 # Stage 6c 3-seed baseline (SetA_NL_ProcPrefix)
│   ├── crrc_stage7a_lrw_pilot.py                      # Stage 7a trap discovery (Gate block + 320d collapse)
│   ├── crrc_stage7c_sinkfree_lrw.py                   # Stage 7c 170.5x Token-0 sink fix & Z-Score Whitening
│   ├── crrc_stage7g_final_verify.py                   # Stage 7g Slot-0 + sharpness guard + zero-sync BF16
│   └── crrc_stage7h_3seed_confirm.py                  # Stage 7h final 3-seed confirmation (5/5 ALL-PASS)
├── reports/
│   ├── CRRC_v8_Final_Report_EN.pdf                    # 4-page Final Technical Report (English)
│   └── CRRC_v8_Final_Report_KO.pdf                    # 4-page Final Technical Report (Korean)
└── docs/
    └── CRRC_v8_Complete_Chronicle_and_Release_Guide.md # Complete Stage 1–7h chronicle & release notes
```

---

## Quick Start (RTX 3060 12GB / CUDA)
```bash
pip install -r requirements.txt

# 1) Interactive CLI Playground (caches checkpoint on first run ~85s, then boots in ~2s)
python crrc_v8_live_playground.py

# 2) Full Stage 7h 3-Seed Confirmation (~7–8 min on RTX 3060)
python experiments/crrc_stage7h_3seed_confirm.py
```

---

## Honest Scope & Out-of-Scope
- **Out-of-scope:** Structured JSON/API logs (use deterministic Regex+Python FSM), open-ended math (`GSM8K` 0-CoT `10.5%`), implicit free-chat routing (requires explicit system invocation).
- **Stage 8 roadmap:** 0-backprop structural schema expansion (5th/6th mutable slots / unseen transition laws) and 2-shot prototype ensembling to tighten `K=32` tail variance (`±9.6%`).

---

## Related Project
- **LRW (Loop–Repel–Write):** https://github.com/hsping25/lrw
