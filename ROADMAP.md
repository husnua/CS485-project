# Roadmap — Angry, Not Older

> **No fixed dates (D1, updated 25 Nov):** we go stage by stage and finish each one **as early as possible**.
> Stages 1–3 run in parallel; a later stage starts as soon as the stages it depends on are done.
> Each stream has GitHub issues; assign yourself to an issue when you start it.

## Stages

```
Stage 0  Setup                                              ✅ done
Stage 1  Evaluation pipeline + training-free baselines      ─┐  ✅ mostly (2nd age/expr model open)
Stage 2  Vanilla Concept Sliders (angry, sad) = baseline    ─┤  ✅ done (text angry, text sad fails, KDEF sad)
Stage 3  Loss terms (AU, identity, attributes, outside)     ─┘  ✅ done (+ face colour)
Stage 4  New loss: retrain sliders with L_CS + new terms        ✅ done (A, AU×3, full)
Stage 5  Face-only slider g(t)·M                                ✅ v1 (step gate + mask); learned g(t) open
Stage 6  Full evaluation, ablations, human study                🟡 test angry+sad+happy, ablations and human study done; report in review
Stage 7  Report → feedback → final report & presentation        🟡 draft in docs/report/draft.md; Overleaf open
```

**When does our method start training?** As soon as the first loss term works with the shared x̂₀ code
(`src/emoslider/xhat.py`), Stage 4 starts with that term alone (L_CS + term) and the other terms are added one by
one as they land — every step is also an ablation row. No need to wait for all four.

**Order if time gets short (D16):** eval → vanilla sliders → loss terms → new loss → `g(t)·M` → ablations →
human study; whatever is unfinished at feedback time is reported as "in progress".

## Compute plan (D4)

- **Local RTX 3070 Laptop (8 GB):** SD1.5 generation, all evaluation metrics, debugging, vanilla slider training
  (fp16/bf16, gradient checkpointing, batch 1).
- **Colab Pro (Hüsnü, via Google AI Pro — L4/A100):** training with the new loss — VAE decode with gradients + ArcFace + LibreFace + LPIPS will
  likely not fit in 8 GB at 512 px. Run the heavy training runs here; keep an eye on compute units.
- Everyone's free Colab T4 can run test-set generation in parallel → split seeds by person.

**Critical path:** evaluation pipeline (S1) → vanilla sliders (S2) → loss terms (S3) → new loss (S4).
Biggest technical risk: getting *gradients* through VAE decode → face crop → LibreFace / ArcFace / CelebA classifier
within GPU memory. Stage 3 must answer this early.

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

## Stage 0 — Setup ✅

- [x] Everyone has push access to the repo; branch/PR rules agreed (README)
- [x] Shared storage: Drive folder with `checkpoints/` and `results/` — D3
- [x] Colab Pro accounts / budget sorted — D4
- [ ] Move pilot notebooks into `notebooks/` (outputs cleared), extract shared code into `src/`
- [x] KDEF terms accepted; data only local + private Drive (no redistribution) — D9
- [x] Freeze the **test protocol**: 30 new test seeds, 6 cells (25/45/65 × W/M), 4 expressions, 25 steps, CFG 7.5,
      512 px. Write seeds to `configs/test_protocol.yaml` and never train on them — D12 ✅

## Stage 1 — Evaluation pipeline + training-free baselines · Stream A · [#2](https://github.com/husnua/CS485-project/issues/2)

One script: `images/ → results table`, so every method is judged the same way.

- [x] Generation script (prompt × seed × method × slider scale) with fixed configs — `generate.py`
- [ ] Metrics
  - [~] Age: ViT age classifier (pilot) ✅ + **second age model** (test-only, TODO): MiVOLO, fallback FairFace — D6
  - [~] Expression: ViT expression classifier ✅ + **second expression classifier** (test-only, HSEmotion — TODO)
  - [x] AUs: AU1, AU4, AU5, AU15, AU17 intensities (LibreFace) — also used in training
  - [x] Identity vs. same-seed neutral (face-recognition model **different** from the training ArcFace): FaceNet (VGGFace2) — D7
  - [x] Outside-face change: LPIPS outside the face-parsing mask
  - [x] Style switch: grayscale detector, framing/crop change, hair-colour change
  - [x] Statistics: per-cell mean Δ, 95% bootstrap CI, sign test (reuse pilot code) — `evaluate.py`
- [ ] Reproduce proposal Table I on the new 30 test seeds (sanity check)
- [ ] Baselines: emotion word in prompt; “calm” control; neutral prompt for first k steps; training-free masked
      mixing of predictions (with E)
- [x] “Same expression strength” matching procedure (scales picked on validation, used on test) (scale search to mean target-emotion prob. 0.6 on validation seeds) — D13
- **Milestone M1:** baseline results table for all training-free baselines.

## Stage 2 — Vanilla Concept Sliders (baseline) · Stream B · [#7](https://github.com/husnua/CS485-project/issues/7)

- [x] Own trainer in `src/` (no fork, D5): `train_slider.py` + `lora.py`; official repo only as reference for L_CS
- [x] Angry slider (text): trained + evaluated on validation seeds — ages faces more than the prompt (docs/findings/2026-11-24-vanilla-angry-slider.md)
- [x] Sad slider (text) with muscle-description prompt — **fails** (2–8% recognized, changes skin tone/clothes): docs/findings/2026-11-25-vanilla-sad-and-simple-sliders.md
- [x] If sad text slider fails (AU1/AU15 not up, classifier still 0/60): image-based slider with 4–6 neutral/sad pairs from KDEF (fallback: hand-picked SD1.5 pairs) — D9 — trainer ready (`train_image_slider.py`, `configs/sliders/image_sad.yaml`), KDEF registration sent, waiting for the mail
- [x] Concept Sliders with and without “preserve” words (baseline) — without kept words ages less but removes clothes / changes skin tone
- [~] Generate training set: neutral SD1.5 portraits, W/M, ages 20–70 **except 25/45/65**, non-test seeds — `train_data.py`
- **Milestone M2:** vanilla sliders evaluated at scales 0.5 / 1 / 1.5 → confirms the problem exists for sliders too.

## Stage 3 — Loss terms · Streams C, D · [#3](https://github.com/husnua/CS485-project/issues/3) [#4](https://github.com/husnua/CS485-project/issues/4) [#5](https://github.com/husnua/CS485-project/issues/5)

Pipeline for every term: noisy neutral latent at late step t → one UNet pass → x̂₀ (DDPM formula) → VAE decode →
(differentiable) face crop/align → network. Do it once with slider on (x̂_on) and off (x̂_off).

- [x] x̂₀ prediction + VAE decode with gradients (`xhat.py`); terms plug into `losses.py`
- [x] Differentiable face crop: fixed box from the neutral image (`xhat.crop_faces`) — D8
- [x] **C:** LibreFace AU model in PyTorch (`au.py`), sensible on KDEF; AU term in `losses.py` — D8
- [x] **C:** ArcFace IR101 identity cosine term (`arcface.py`)
- [~] **D:** CelebA classifier `s` (`train_attr.py`) — training on Colab
- [x] **D:** LPIPS-VGG outside the face mask (+ extra face-colour term)
- [ ] Unit test per term: does it move in the right direction on hand-picked image pairs?
- **Milestone M3 (go/no-go):** all four terms differentiable and fit in memory. If one fails → fallback in DECISIONS.md.

## Stage 4 — New loss: retrain the sliders · Streams B + C + D

Add terms one at a time, evaluate after each (this also produces the ablations):

- [x] L_CS + AU term (τ 2 angry / 1.5 sad, t 100–400)
- [x] + identity term
- [x] + attribute term (removes the aging — docs/findings/2026-11-25-full-method-with-gate.md)
- [x] + background LPIPS term (+ face colour)
- [~] λ from gradient probe + AU×3 step; full grid not run — Tune λ_AU, λ_id, λ_attr, λ_bg, τ on a **validation** seed set (not test): staged grid, ≈10 short runs per slider — D14
- **Milestone M4:** angry & sad sliders that beat vanilla sliders on age shift without losing expression strength.

## Stage 5 — Face-only slider g(t)·M · Stream E · [#6](https://github.com/husnua/CS485-project/issues/6)

- [x] Multiply each LoRA output by `g(t)·M` (M resized to each UNet resolution)
- [~] `g(t)`: step function done (`--slider-start`, `slider_start_frac`); learned g(t) open
- [x] Mask M at inference (`--face-mask`, SegFormer parser) — two-pass — BiSeNet on the same-seed slider-off image (D10)
- [x] Combine with Stage 4 loss (`new_angry_g`; the gate removes the expression of the KDEF sad slider; the text slider `new_sad_text_g` with "weeping, sorrowful" works with g·M — docs/findings/2026-12-23-sad-search.md)
- **Milestone M5:** final method = new loss + g(t)·M.

## Stage 6 — Full evaluation, ablations, human study · all · [#8](https://github.com/husnua/CS485-project/issues/8)

- [~] Test split done for the main rows (docs/findings/2026-11-25-test-angry.md); all methods × scales 0.5/1/1.5 × matched expression strength on the frozen test protocol
- [ ] Ablations: each loss term, M, g(t)
- [ ] Happy sanity check: our changes must not hurt happy (proposal §IV)
- [x] Human study: blind raters judge (a) is it sad/angry, (b) which face looks older (incl. 45-year-old men) — Google Forms, target 60 raters (at least 30), 15 questions (D11 update); done 24 Dec with 46 raters: plain slider judged older in 68% [57, 78], `docs/human_study/results.md`
- [ ] Final tables + qualitative figure grid
- **Milestone M6:** results frozen.

## Stage 7 — Report → feedback → final report & presentation · all · [#9](https://github.com/husnua/CS485-project/issues/9)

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
