# Roadmap — Angry, Not Older

> **Target (D1): ~88% of the project done by Sunday 29 Nov 2026, then get feedback.**
> That is 5 days, so phases 1–5 run in parallel, not one after another. Each stream has GitHub issues; assign yourself to an issue when you start it.
> The phase sections below list the full task set; the sprint says what must exist by when.

## Sprint to Sunday 29 Nov

| Day | Must be true at end of day | Who |
|---|---|---|
| **Tue 24 / Wed 25** | Repo access for all; test/val/train seeds frozen (D12); everyone's environment runs SD1.5. Streams A–E started. | all |
| **Wed 25** | A: generation + metrics script runs on the pilot images. B: first vanilla angry slider trained. C/D: each loss term computes on one image. | A–E |
| **Thu 26** | A: Table I reproduced on test seeds + prompt baselines. B: vanilla angry & sad sliders evaluated. C/D: gradients flow through x̂ → VAE → term, fits in memory. **Go/no-go on each loss term (M3).** | A–E |
| **Fri 27** | New loss integrated (B+C+D), angry & sad sliders trained with it. E: `g(t)·M` implemented + masked-mixing baseline result. | B–E |
| **Sat 28** | Final method (loss + `g(t)·M`) trained. Full evaluation on test protocol, scales 0.5/1/1.5. Most important ablations (each loss term off). Human-study form ready. | all |
| **Sun 29** | Results tables + qualitative grid + report draft (method, setup, results, limitations) → **send for feedback.** | all |

**What "88%" means here (left for after feedback):** full λ tuning grid, remaining ablations (M only, g(t) learned vs. fixed),
human study with enough raters, image-based sad slider if the text one works, polishing the report.

**If a day slips (D16):** no formal cut list — keep going in priority order (eval → vanilla sliders → loss terms → new loss →
`g(t)·M` → ablations → human study); whatever is unfinished on Sunday is reported as "after feedback".

## Big picture

```
Phase 0  Setup                                           Tue 24
Phase 1  Evaluation pipeline + training-free baselines   Wed 25 – Thu 26   ─┐
Phase 2  Vanilla Concept Sliders (angry, sad)             Wed 25 – Thu 26   ─┤ parallel
Phase 3  Differentiable loss components (feasibility)     Wed 25 – Thu 26   ─┘
Phase 4  New loss  L = L_CS + AU + id + attr + bg         Fri 27
Phase 5  Face-only slider  g(t)·M                         Thu 26 – Sat 28
Phase 6  Full evaluation, (key) ablations, human study    Sat 28 (rest after feedback)
Phase 7  Report draft → feedback                          Sun 29
```

## Compute plan (D4)

- **Local RTX 3070 Laptop (8 GB):** SD1.5 generation, all evaluation metrics, debugging, vanilla slider training
  (fp16/bf16, gradient checkpointing, batch 1).
- **Colab Pro (Hüsnü, via Google AI Pro — L4/A100):** training with the new loss — VAE decode with gradients + ArcFace + LibreFace + LPIPS will
  likely not fit in 8 GB at 512 px. Run the heavy training runs here; keep an eye on compute units.
- Everyone's free Colab T4 can run test-set generation in parallel → split seeds by person.

**Critical path:** evaluation pipeline (P1) → vanilla sliders (P2) → differentiable losses (P3) → new loss (P4).
Biggest technical risk: getting *gradients* through VAE decode → face crop → LibreFace / ArcFace / CelebA classifier
within GPU memory. Phase 3 must answer this early.

## Work streams (5 people)

| Stream | Scope | Issues (assign yourself when you start) |
|---|---|---|
| A. Eval & baselines | test set generation, all metrics, training-free baselines, results tables | [#2](https://github.com/husnua/CS485-project/issues/2) |
| B. Sliders core | port Concept Sliders to our codebase, text & image sliders, training loop | [#7](https://github.com/husnua/CS485-project/issues/7) |
| C. Expression losses | LibreFace AU term (differentiable), ArcFace identity term | [#3](https://github.com/husnua/CS485-project/issues/3), [#4](https://github.com/husnua/CS485-project/issues/4) |
| D. Preservation losses | CelebA attribute classifier `s`, face-parsing mask, LPIPS-outside-face | [#5](https://github.com/husnua/CS485-project/issues/5) |
| E. Architecture | `g(t)·M` gated LoRA, masked-mixing baseline, inference-time mask | [#6](https://github.com/husnua/CS485-project/issues/6) |
| All | human rater study, findings log, report | [#8](https://github.com/husnua/CS485-project/issues/8), [#9](https://github.com/husnua/CS485-project/issues/9) |

---

## Phase 0 — Setup (Tue 24)

- [ ] Everyone has push access to the repo; branch/PR rules agreed (README)
- [ ] Shared storage for images/checkpoints (Drive folder or HF Hub org) — D3
- [ ] Colab Pro accounts / budget sorted — D4
- [ ] Move pilot notebooks into `notebooks/` (outputs cleared), extract shared code into `src/`
- [ ] One person accepts KDEF terms and puts it on Drive (only needed if the sad text slider fails) — D9
- [ ] Freeze the **test protocol**: 30 new test seeds, 6 cells (25/45/65 × W/M), 4 expressions, 25 steps, CFG 7.5,
      512 px. Write seeds to `configs/test_protocol.yaml` and never train on them — D12 ✅ done

## Phase 1 — Evaluation pipeline + training-free baselines (Wed 25 – Thu 26) · Stream A

One script: `images/ → results table`, so every method is judged the same way.

- [x] Generation script (prompt × seed × method × slider scale) with fixed configs — `generate.py`
- [ ] Metrics
  - [~] Age: ViT age classifier (pilot) ✅ + **second age model** (test-only, TODO): MiVOLO, fallback FairFace — D6
  - [~] Expression: ViT expression classifier ✅ + **second expression classifier** (test-only, HSEmotion — TODO)
  - [ ] (TODO) AUs: AU1, AU4, AU5, AU15, AU17 intensities (LibreFace)
  - [x] Identity vs. same-seed neutral (face-recognition model **different** from the training ArcFace): FaceNet (VGGFace2) — D7
  - [x] Outside-face change: LPIPS outside the face-parsing mask
  - [x] Style switch: grayscale detector, framing/crop change, hair-colour change
  - [x] Statistics: per-cell mean Δ, 95% bootstrap CI, sign test (reuse pilot code) — `evaluate.py`
- [ ] Reproduce proposal Table I on the new 30 test seeds (sanity check)
- [ ] Baselines: emotion word in prompt; “calm” control; neutral prompt for first k steps; training-free masked
      mixing of predictions (with E)
- [ ] “Same expression strength” matching procedure (scale search to mean target-emotion prob. 0.6 on validation seeds) — D13
- **Milestone M1:** baseline results table for all training-free baselines.

## Phase 2 — Vanilla Concept Sliders (Wed 25 – Thu 26) · Stream B

- [x] Own trainer in `src/` (no fork, D5): `train_slider.py` + `lora.py`; official repo only as reference for L_CS
- [ ] Angry slider (text): c+ / c− prompts, train, evaluate with Phase 1 pipeline
- [ ] Sad slider (text) with muscle-description prompt (“mouth corners pulled down, inner eyebrows raised”)
- [ ] If sad text slider fails (AU1/AU15 not up, classifier still 0/60): image-based slider with 4–6 neutral/sad pairs from KDEF (fallback: hand-picked SD1.5 pairs) — D9
- [ ] Concept Sliders with and without “preserve” words (baseline)
- [ ] Generate training set: neutral SD1.5 portraits, W/M, ages 20–70 **except 25/45/65**, non-test seeds
- **Milestone M2:** vanilla sliders evaluated at scales 0.5 / 1 / 1.5 → confirms the problem exists for sliders too.

## Phase 3 — Differentiable loss components (Wed 25 – Thu 26) · Streams C, D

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

## Phase 4 — New loss (Fri 27) · Streams B + C + D

Add terms one at a time, evaluate after each (this also produces the ablations):

- [ ] L_CS + AU term (τ, which AUs, which t range)
- [ ] + identity term
- [ ] + attribute term
- [ ] + background LPIPS term
- [ ] Tune λ_AU, λ_id, λ_attr, λ_bg, τ on a **validation** seed set (not test): staged grid, ≈10 short runs per slider — D14
- **Milestone M4:** angry & sad sliders that beat vanilla sliders on age shift without losing expression strength.

## Phase 5 — Face-only slider g(t)·M (Thu 26 – Sat 28) · Stream E

- [ ] Multiply each LoRA output by `g(t)·M` (M resized to each UNet resolution)
- [ ] `g(t)`: learned per-timestep weight; compare with fixed start-step baseline
- [ ] Mask M at inference: two-pass — BiSeNet on the same-seed slider-off image (D10)
- [ ] Combine with Phase 4 loss
- **Milestone M5:** final method = new loss + g(t)·M.

## Phase 6 — Full evaluation, ablations, human study (Sat 28; rest after feedback) · all

- [ ] All methods × scales 0.5/1/1.5 × matched expression strength on the frozen test protocol
- [ ] Ablations: each loss term, M, g(t)
- [ ] Happy sanity check: our changes must not hurt happy (proposal §IV)
- [ ] Human study: blind raters judge (a) is it sad/angry, (b) which face looks older (incl. 45-year-old men) — Google Forms, 15–20 raters, 3 methods (D11)
- [ ] Final tables + qualitative figure grid
- **Milestone M6:** results frozen.

## Phase 7 — Report draft → feedback (Sun 29), final report & presentation after · all

Course guideline (CS485/585): paper format, **IEEE double-column template (Overleaf)**, **≤ 8 pages of content**
(references may go beyond), must include an **abstract** and a **literature review**, code in **PyTorch**, and every
dataset needs a link/reference. Novelty must be a new loss / architecture / functionality — not only tuning (ours:
new loss + face-only `g(t)·M` slider).

- [ ] Overleaf project from the IEEE double-column template; everyone added
- [ ] Sections: Abstract · Introduction · Related Work (literature review: T2I bias, Concept Sliders & other
      editing methods, AU / face-attribute models) · Method · Experimental Setup (data, models, protocol) ·
      Results · Ablations · Limitations · Conclusion
- [ ] Dataset links/refs: SD1.5 generated portraits (our protocol), CelebA, KDEF (if used), model cards
- [ ] Mention changes vs. proposal (FACES dropped → KDEF / generated pairs; second test models) — D9, D17
- [ ] Report sections split by stream owners; one person edits for consistency; check the 8-page limit
- [ ] Figures: Table I vs. ours, qualitative grid, ablation table, g(t) plot
- [ ] Presentation + demo (slider at several scales)

## Fallbacks (if something blocks)

| Risk | Fallback |
|---|---|
| LibreFace not differentiable / too slow | other PyTorch AU model (e.g. OpenGraphAU), or replace AU term by expression-classifier logit (but then use another classifier for testing) |
| Memory too high for x̂ decode with grads | smaller crop, decode at lower res, fewer steps per batch, only late t, gradient checkpointing |
| Sad text slider fails | image-based slider (pairs from KDEF, else hand-picked SD1.5 pairs) |
| CelebA classifier poor on SD images | drop to fewer attributes / use pretrained FairFace for age & gender |
| Not enough time | drop g(t) (keep fixed M), keep loss terms that work; report the rest as negative results |
