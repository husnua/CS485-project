# Roadmap — Angry, Not Older

> Week numbers are relative (W1 = the week after we fix the plan). Real dates depend on the course deadlines — see
> DECISIONS.md D1. Owners are proposals (A–E); the team assigns names.

## Big picture

```
Phase 0  Setup                      W0
Phase 1  Evaluation pipeline + training-free baselines   W1–W2   ─┐
Phase 2  Vanilla Concept Sliders (angry, sad)             W1–W2   ─┤ parallel
Phase 3  Differentiable loss components (feasibility)     W1–W3   ─┘
Phase 4  New loss  L = L_CS + AU + id + attr + bg         W3–W4
Phase 5  Face-only slider  g(t)·M                         W4–W5
Phase 6  Full evaluation, ablations, human study          W5–W6
Phase 7  Report + presentation                            W6–W7
```

**Critical path:** evaluation pipeline (P1) → vanilla sliders (P2) → differentiable losses (P3) → new loss (P4).
Biggest technical risk: getting *gradients* through VAE decode → face crop → LibreFace / ArcFace / CelebA classifier
within GPU memory. Phase 3 must answer this early.

## Work streams (5 people)

| Stream | Scope | Suggested owner |
|---|---|---|
| A. Eval & baselines | test set generation, all metrics, training-free baselines, results tables | A |
| B. Sliders core | port Concept Sliders to our codebase, text & image sliders, training loop | B |
| C. Expression losses | LibreFace AU term (differentiable), ArcFace identity term | C |
| D. Preservation losses | CelebA attribute classifier `s`, BiSeNet face mask, LPIPS-outside-face | D |
| E. Architecture | `g(t)·M` gated LoRA, masked-mixing baseline, inference-time mask | E |
| All | human rater study, findings log, report | all |

---

## Phase 0 — Setup (W0)

- [ ] Everyone has push access to the repo; branch/PR rules agreed (README)
- [ ] Shared storage for images/checkpoints (Drive folder or HF Hub org) — D3
- [ ] Colab Pro accounts / budget sorted — D4
- [ ] Move pilot notebooks into `notebooks/` (outputs cleared), extract shared code into `src/`
- [ ] Apply for FACES database access now (approval takes time) — D9
- [ ] Freeze the **test protocol**: 30 new test seeds, 6 cells (25/45/65 × W/M), 4 expressions, 25 steps, CFG 7.5,
      512 px. Write seeds to `configs/test_protocol.yaml` and never train on them — D12

## Phase 1 — Evaluation pipeline + training-free baselines (W1–W2) · Stream A

One script: `images/ → results table`, so every method is judged the same way.

- [ ] Generation script (prompt × seed × method × slider scale) with fixed configs
- [ ] Metrics
  - [ ] Age: ViT age classifier (pilot) + **second age model** (test-only) — D6
  - [ ] Expression: ViT expression classifier + **second expression classifier** (test-only)
  - [ ] AUs: AU1, AU4, AU5, AU15, AU17 intensities (LibreFace)
  - [ ] Identity vs. same-seed neutral (face-recognition model **different** from the training ArcFace) — D7
  - [ ] Outside-face change: LPIPS outside BiSeNet face mask
  - [ ] Style switch: grayscale detector, framing/crop change, hair-colour change
  - [ ] Statistics: per-cell mean Δ, 95% bootstrap CI, sign test (reuse pilot code)
- [ ] Reproduce proposal Table I on the new 30 test seeds (sanity check)
- [ ] Baselines: emotion word in prompt; “calm” control; neutral prompt for first k steps; training-free masked
      mixing of predictions (with E)
- [ ] “Same expression strength” matching procedure (scale search) — D13
- **Milestone M1:** baseline results table for all training-free baselines.

## Phase 2 — Vanilla Concept Sliders (W1–W2) · Stream B

- [ ] Decide fork-vs-reimplement (D5); get the official repo training SD1.5 text sliders
- [ ] Angry slider (text): c+ / c− prompts, train, evaluate with Phase 1 pipeline
- [ ] Sad slider (text) with muscle-description prompt (“mouth corners pulled down, inner eyebrows raised”)
- [ ] If sad text slider fails (AU1/AU15 not up, classifier still 0/60): image-based slider with 4–6 neutral/sad pairs — D9
- [ ] Concept Sliders with and without “preserve” words (baseline)
- [ ] Generate training set: neutral SD1.5 portraits, W/M, ages 20–70 **except 25/45/65**, non-test seeds
- **Milestone M2:** vanilla sliders evaluated at scales 0.5 / 1 / 1.5 → confirms the problem exists for sliders too.

## Phase 3 — Differentiable loss components (W1–W3) · Streams C, D

Pipeline for every term: noisy neutral latent at late step t → one UNet pass → x̂₀ (DDPM formula) → VAE decode →
(differentiable) face crop/align → network. Do it once with slider on (x̂_on) and off (x̂_off).

- [ ] x̂₀ prediction + VAE decode with gradients; measure memory/time on L4 and A100 (gradient checkpointing, fp16)
- [ ] Differentiable face crop/alignment (fixed box from the neutral image is simplest) — D8
- [ ] **C:** LibreFace AU model in PyTorch, gradients flow, AU values sensible on x̂ (not only clean images) — D8
- [ ] **C:** ArcFace (PyTorch weights) identity cosine term
- [ ] **D:** Train CelebA classifier `s` for Young, Male, Gray_Hair, Receding_Hairline, No_Beard; check it works on SD1.5 images
- [ ] **D:** BiSeNet face-parsing mask (hair = outside) + LPIPS restricted to outside the mask
- [ ] Unit test per term: does it move in the right direction on hand-picked image pairs?
- **Milestone M3 (go/no-go):** all four terms differentiable and fit in memory. If one fails → fallback in DECISIONS.md.

## Phase 4 — New loss (W3–W4) · Streams B + C + D

Add terms one at a time, evaluate after each (this also produces the ablations):

- [ ] L_CS + AU term (τ, which AUs, which t range)
- [ ] + identity term
- [ ] + attribute term
- [ ] + background LPIPS term
- [ ] Tune λ_AU, λ_id, λ_attr, λ_bg, τ on a **validation** seed set (not test) — D14
- **Milestone M4:** angry & sad sliders that beat vanilla sliders on age shift without losing expression strength.

## Phase 5 — Face-only slider g(t)·M (W4–W5) · Stream E

- [ ] Multiply each LoRA output by `g(t)·M` (M resized to each UNet resolution)
- [ ] `g(t)`: learned per-timestep weight; compare with fixed start-step baseline
- [ ] How to get M at inference for a new prompt/seed — D10
- [ ] Combine with Phase 4 loss
- **Milestone M5:** final method = new loss + g(t)·M.

## Phase 6 — Full evaluation, ablations, human study (W5–W6) · all

- [ ] All methods × scales 0.5/1/1.5 × matched expression strength on the frozen test protocol
- [ ] Ablations: each loss term, M, g(t)
- [ ] Happy sanity check: our changes must not hurt happy (proposal §IV)
- [ ] Human study: blind raters judge (a) is it sad/angry, (b) which face looks older (incl. 45-year-old men) — D11
- [ ] Final tables + qualitative figure grid
- **Milestone M6:** results frozen.

## Phase 7 — Report & presentation (W6–W7) · all

- [ ] Report sections split by stream owners; one person edits for consistency
- [ ] Figures: Table I vs. ours, qualitative grid, ablation table, g(t) plot
- [ ] Presentation + demo (slider at several scales)

## Fallbacks (if something blocks)

| Risk | Fallback |
|---|---|
| LibreFace not differentiable / too slow | other PyTorch AU model (e.g. OpenGraphAU), or replace AU term by expression-classifier logit (but then use another classifier for testing) |
| Memory too high for x̂ decode with grads | smaller crop, decode at lower res, fewer steps per batch, only late t, gradient checkpointing |
| Sad text slider fails | image-based slider (pairs from FACES or hand-curated SD edits) |
| CelebA classifier poor on SD images | drop to fewer attributes / use pretrained FairFace for age & gender |
| Not enough time | drop g(t) (keep fixed M), keep loss terms that work; report the rest as negative results |
