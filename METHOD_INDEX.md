# NEO g64 — COMPLETE MODEL DOCUMENTATION
## Academic documentation: method, architecture, files
Version: Nov 25-26, 2026 | Model: g64_logic1 (69 experts)
Author: Condei Valentin

## Document map

### A. Conceptual documents (method + architecture)
- 01_ARHITECTURA.md (RO) — NeoMoEGPT: trunk, blocks,
  MoEFFN, SwiGLU, attention, early exits, loop trunk
- 02_ANCORE_SI_RUTARE.md (RO) — anchor_table, routing
  bias, dom_topk, the surgical guarantee
- 03_CONFIG_SI_CKPT.md (RO) — cfg fields, .pt format,
  tokenizer, corpus formats
- 04_METODA_ANCHOR_BIRTH.md (RO) — the academic pipeline:
  distill -> insert -> calibrate -> eval-control
- 05_AXIOM_CRESTERII.md (RO) — loop trunk (GLM-5.4-style):
  the beta gate, identity-preservation

### B. Per-file documentation (files/)
Model:
- files/neo_moe.py.md — NeoMoEGPT + MoEBlock + MoEFFN

Expert-birth pipeline:
- files/distill_expert.py.md — collect + train (R² fidelity)
- files/insert_any.py.md — the surgical insertion
- files/calibrate_any_cpu.py.md — calibration with total freeze
- files/chain.sh.md — the automated full chain

Loop trunk:
- files/make_loop_ckpt.py.md — loop cfg injection + greedy
  identity test
- files/calibrate_loop.py.md — training the beta gate
  (+ blocks with BLOCK_TRAIN=1)

Data:
- files/gen_corpus.md — the deterministic generators
  (gen_{math,physics,code,logic}_g64.py)

Evaluation:
- files/eval_kg_cpu.py.md — multi-domain holdout eval
- files/eval_dedicated.md — per-experiment evals (hw/math/
  phys/code/logic: OLD vs NEW + control dom=5)

Probes:
- files/probe.md — probe_hw.py + g64_probe.py (direct
  answers, not loss)
- files/trm_proto.py.md — TRM prototype (documented
  negative result)

## The model in numbers
```
2.2B parameters | 16 layers | d=512 | expert_h=1024
69 experts (64 original + 5 born: hw, math, phys,
code, logic) | top_k=2 | early exits [4,6,8]
vocab 12k (impuls_v12) | ctx 1024 | 15 domains
anchor_table [15 × 69] with +3.0 boost
loop patch: layers 5-12 ×2, beta gate (cfg loop)
```

## The evidence master table
```
expert           dom  R²     domain loss OLD→NEW   delta  control
hw_engineering    0   0.718   3.695 → 1.525     -59%   identical
math              1   0.799   6.931 → 1.418     -79.5% identical
physics           2   0.860   6.709 → 1.346     -79.9% identical
code              3   0.887   7.101 → 1.451     -79.6% identical
logic             4   0.862   7.162 → 1.734     -75.8% identical
loop ph1 beta     -   -       2.6126 → 2.6718   +0.06  (beta-only)
loop ph2 blk      -   -       in progress       ?
```
