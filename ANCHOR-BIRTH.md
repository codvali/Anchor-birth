# ANCHOR-BIRTH — the NEO proprietary method
## Domain-anchored expert birth with a falsifiability proof
Position paper draft v0.1 — Nov 25-26, 2026 — Condei Valentin — NEO project
Purpose: positioning document for funders + paper foundation.

---

## 1. The problem

Growing an LLM today requires one of two paths:
- Full RETRAIN (expensive, forgets prior knowledge)
- Fine-tune (contaminates the whole model — catastrophic
  forgetting)

Recent literature partially solves this via MoE growth
(expert growth methods): add experts without touching
the rest. But all of them do mass growth — generic experts,
learned routing, no control over WHO answers on WHAT domain.

For an agent (AXEL) acting in the real world, "whoever the
router happens to pick" is unacceptable: a wrong tool_call
is a wrong physical action.

## 2. The ANCHOR-BIRTH method (3 combined mechanisms —
   none novel alone, the combination unoccupied in literature)

```
M1 — ANCHOR TABLE [n_dom × n_expert]:
     a +3.0 bias forced into the router -> the DOMAIN's
     expert is GUARANTEED in routing (~25% measured),
     not suggested. The domain chooses the expert, not
     the learned router.

M2 — EXPERT-BIRTH PIPELINE (4 steps):
     distill (collect MoE input/output pairs on the domain
     corpus) -> train a standalone SwiGLU expert (R²
     measured) -> insert (cloned across all layers +
     trained weights at target layer + new anchor_table
     row) -> calibrate (freeze EVERYTHING, gradient ONLY
     on the new expert + optionally its gate row =
     zero global risk).

M3 — FALSIFIABILITY HARNESS:
     every expert is evaluated on holdout vs the old model
     PLUS a control: the same corpus routed through a NON-
     anchored domain -> loss MUST be identical = isolation
     proven, not assumed.
```

## 3. Evidence (5/5 experiments, one night, CPU-only)

Model: NEO g64, 2.2B total, 16 layers, d=512, 64→69 experts,
top_k=2, early exits [4,6,8], vocab 12k, ctx 1024.

```
expert           dom  R²     domain loss OLD→NEW   delta   control
hw_engineering    0   0.718   3.695 → 1.525      -59%    identical
math              1   0.799   6.931 → 1.418      -79.5%  identical
physics           2   0.860   6.709 → 1.346      -79.9%  identical
code              3   0.887   7.101 → 1.451      -79.6%  identical
logic             4   0.862   7.162 → 1.734      -75.8%  identical
```

- 5/5 succeed, zero measurable forgetting (controls identical
  to the 4th decimal)
- Cost per expert: ~4-5h CPU (zero GPU!), ~25M parameters
- All artifacts reproducible (scripts + corpora)

## 4. What is NEW (the method claim)

a) GUARANTEED ROUTING: anchors are not a suggestion, they
   are a structural constraint — transaction predictability
   for agents. Literature: routers learn to suggest; we
   FORCE.

b) PROVEN ISOLATION, not assumed: the "same corpus through
   a foreign domain -> identical loss" control turns "no
   forgetting" from a promise into a measurement. Nobody
   reports this in the literature.

c) EXPERTS AS FILES: expert_neo_*.pt = distributable,
   installable, auditable units of knowledge —
   "knowledge DLLs" (an existing concept; we have it
   working).

d) SLEEPER DESIGN (empirically discovered): the new expert's
   gate stays FROZEN during calibration — training it pulls
   the slot at every token on ANY domain (universal
   pollution). The anchor is the routing; the expert is a
   sleeper: silent until its domain calls it.

## 4b. Related work — name & mechanism check (Nov 25)

"Anchor" exists in MoE literature — but with different
mechanisms:

| Approach | What it does | Difference from ANCHOR-BIRTH |
|----------|--------------|------------------------------|
| Soft prior on routing | suggests the domain via a statistical prior | they suggest via prior; we FORCE via table |
| Routing distribution alignment | aligns the routing distribution across contexts | they align distributions; we anchor per domain |
| Learnable semantic anchors | learned routing vectors | their anchors are routing vectors, not domain guarantees |
| Expert projection from embeddings | adds new experts via projection from domain embeddings — closest approach | they project expert-embeddings; we distill+insert+hard-anchor + falsifiability control |
| Expert mass growth | adds generic experts with no named domains | no anchors, no named domains, no foreign control |
| Domain LoRAs + hard router | frozen domain adapters + learned router | they compose adapters on a dense model + learned router; we have in-model experts + tabular guaranteed anchor + isolation control |

Honest corrected claim: we are not first with "anchor" as
a word — we are (to our knowledge) first with anchoring as
a GUARANTEED TABULAR CONSTRAINT + a birth pipeline with
measured isolation control. The name ANCHOR-BIRTH does not
collide with any of the above ("birth" is not used in the
literature).

## 5. Honest limits (credibility = trust)

- Direct-answer probe (30 Qs) unchanged: experts give
  domain knowledge, not articulation — the 512-embd trunk
  remains the fluency ceiling.
- Roadmap fix: LOOP TRUNK (axis 6, implemented, phase 2
  running) + trunk grown (internal growth pipeline).

## 6. Commercial applicability (the pitch)

- AXEL: every tool/domain = an expert file. New tools =
  new experts, no retraining. Auditable: "which expert
  answered" always has an answer.
- On-prem/edge: small model + hot-plug experts = knowledge
  installable on machines without cloud.
- Verticalization: one expert per client/industry — same
  trunk, different expert banks. Licensable.

## 7. Why it is defensible as a method

- The anchor+insert+control combination does not appear in
  the literature (growth methods have no anchors; looped
  models have no domain-anchored experts; small recursive
  models have no MoE at all).
- The evidence is falsifiable and reproducible — a
  methodological standard above most industry work.
- The RO + agentic + verifiable niche = the data and
  context are ours, not theirs.

## 8. Next steps toward paper/funding

1. Extended series: dup-anchors (multi-experts per domain)
   — the path to 256.
2. Loop+anchor combination (phase 2 in progress) — the
   first intersection: adaptive compute per domain.
3. GPU version (on GPU0 release): time/expert under 1h —
   the "a new expert overnight" pitch becomes "in an hour".
4. Formal writing: abstract, related work, ablations
   (controls already exist), figures (ROUTING_MAP exists).

---

## COMPONENT 2 — ANCHOR-LOOP: anchor-conditioned recursion budget (2026-11-26)

The second method of the family: domain-adaptive compute
through the anchor_table, not through a learned router.

### Mechanism (implemented + verified in the model implementation v2)
- beta_dom [n_dom+1, n-1]: the recursion budget is a
  DECLARED per-domain policy (table), not a learned decision
- skip-compute: at inference, |beta_dom| <= threshold => the
  extra pass is NOT computed at all (verified zero cost:
  dlogit=0.000000 under threshold 0.001)
- asymmetric routing: pass1 anchored (+3.0, the domain expert
  supplies knowledge), pass2 unanchored (the trunk integrates
  freely)
- the formula: one domain = one expert + one thinking budget

### Positioning vs existing approaches
Methods exist that allocate compute adaptively — per-token
halting, block skipping, recursive depth decided by learned
routers. They share one principle: the thinking budget is
decided by an auxiliary trained network — opaque and
unguaranteed.
OUR DISTINCTION: in ANCHOR-LOOP the budget is NOT learned —
it is a declared, auditable tabular constraint, composed
with forced expert routing. A single domain anchor decides
both WHICH expert answers and HOW MUCH the model thinks.
We know of no approach that makes this composition.
(internal note: a formal submission requires a standard
references section — an academic requirement, separate
from this document's content)

### Evidence to date
- skip-compute + per-domain isolation + asymmetric routing:
  mathematically verified on ckpt_loop2d.pt
- loop phase 2 (scalar beta): -33% holdout loss, attribution
  control in progress
- phase 3 (prepared): 20k-row multi-step reasoning corpus
  + beta_dom + multi-step probes

---

## COMPONENT 3 — ANCHOR-ECHO: the draft decides the thinking budget (2026-11-26)

The third method of the family — the most valuable: loop
control is SELF-REFERENTIAL. Full doc: NEO_METODA_ANCHOR_ECHO.md (RO)

- PASS1: normal forward; the existing exit heads [4,6,8]
  produce a DRAFT + its entropy (zero new parameters)
- DECISION: low entropy => emit directly (skip-compute
  verified, zero cost); high => pass2
- PASS2 (echo): input injection (re-read the problem) +
  declared or DISCOVERED anchor (experts that fired on
  pass1 -> deduced domain -> forced) => works WITHOUT
  dom_ids at inference
- Training: draft loss + final loss + depth sampling
- Claim: the first system where the DRAFT decides the
  thinking — not an external auxiliary module
