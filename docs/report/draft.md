# Report draft — Angry, Not Older: Expression-Only Emotion Sliders for Text-to-Image Diffusion

> **Superseded (23 Dec):** the report is now written in [`latex/main.tex`](latex/main.tex); this file is kept for its notes.
> Correction: the face mask M is applied only at inference; only the gate g(t) is also used in training.
>
> Working draft in Markdown so everyone can edit it in the repo; it moves to the IEEE double-column Overleaf
> template (≤ 8 pages + references, D17) when the numbers are final. `[TODO]` = needs results or a decision.
> Numbers marked *val* are validation-seed results; final tables use the frozen test seeds (D12).

## Abstract (draft, ~150 words)

Text-to-image models do not edit facial expressions in isolation: asking Stable Diffusion 1.5 for an angry or sad
face also makes the person look older, changes hair, clothes and photo style, and "sad" is almost never rendered.
Concept Sliders, a popular LoRA-based editing method, inherit and even amplify these side effects: on our
validation protocol an angry slider ages faces by half a decade and loses much of the identity, a text slider
trained with the word "sad" hardly ever produces sad faces, and an image-based sad slider trained on six KDEF pairs produces sadness but
imports the skin tone and look of the dataset. We propose an expression-only slider: (1) a new training loss that
decodes the model's clean-image estimate x̂₀ with and without the slider and asks the emotion's action units to
appear (LibreFace) while identity (ArcFace), age/gender/hair attributes (CelebA classifier), everything outside the
face (LPIPS) and the face colour stay unchanged, and (2) a face-only slider `g(t)·M` that is off for the first
denoising steps (time gate) and acts only inside a face mask. On 180 held-out test pairs, at the same anger
recognition (64%) our slider shifts the predicted age bin by +0.12 [0.03, 0.20] vs. +0.34 [0.25, 0.43] for a
Concept Slider with the same gate and mask, and by +0.00 vs. +0.18 under a second age model (FairFace) never used
in training; a leave-one-out ablation shows the gate and the attribute term matter most. For
sadness, a wording that the model can draw ("weeping, sorrowful") makes the same method work: 55% mean recognition
vs. 10% for the prompt, at identity 0.64 vs. 0.24–0.27 for the KDEF-based sliders, and at matched sadness our loss
reduces the age shift from +0.49 to +0.16.

## 1. Introduction
- Problem: emotion words change more than the expression (pilot, Table I; Wei et al. 2026 report this bias in
  eight models but give no remedy).
- Concept Sliders give continuous control but nothing checks age or identity; our measurements show they make it
  worse (Section 5.1).
- Contributions:
  1. A measurement protocol (frozen seeds, same-seed references, age / expression / identity / outside-face /
     style / skin-tone metrics with held-out test models).
  2. A new loss on decoded x̂₀ with an action-unit term and four preservation terms.
  3. A face-only slider architecture `g(t)·M` (time gate + face mask): the gate is used in training and at inference, the mask only at inference.
  4. Evidence that text sliders can express sadness when the wording is one the model can draw, and that image
     sliders carry dataset bias; with such a wording our method gives recognizable sadness while keeping identity
     and skin colour (Section 5.4, Limitations).

## 2. Related work (literature review — required by the guideline)
- **Diffusion models & SD1.5**: Ho et al. 2020 (DDPM, x̂₀ formula); Rombach et al. 2022 (latent diffusion).
- **Editing / control**: Concept Sliders (Gandikota et al. 2024; text and image sliders); prompt-to-prompt style
  attention editing; masked / region-restricted editing; LoRA (Hu et al. 2022). [TODO 2–3 more editing papers]
- **Bias in generated faces**: Wei et al. 2026 (emotion-driven demographic bias in 8 models). [TODO: 1–2 more
  T2I bias papers]
- **Facial analysis used as supervision**: FACS (Ekman & Friesen 1978); LibreFace (Chang et al. 2024); ArcFace
  (Deng et al. 2019); CelebA attributes (Liu et al. 2015); LPIPS (Zhang et al. 2018); face parsing (BiSeNet, Yu et
  al. 2018 — we use a SegFormer face parser trained on CelebAMask-HQ, D19).

## 3. Method

### 3.1 Concept Slider (baseline)
LoRA on the UNet's transformer blocks (rank 4, no cross-attention), scale s at inference. Text slider loss
`L_CS = ‖ε_θ(x_t, c) − [ε(x_t, c) + s·η·(ε(x_t, c₊) − ε(x_t, c₋))]‖²` with x_t obtained by partially denoising
with the slider on; trained bidirectionally (s = ±1). Image slider: pairs of the same person (neutral / emotion),
same noise, slider +s on the emotion image and −s on the neutral image must both predict that noise.

### 3.2 New loss on decoded x̂₀
Neutral SD1.5 training portraits (training ages only, seeds ≥ 10000). Add noise at a late step t ∈ [100, 400],
predict with slider off/on, `x̂₀ = (x_t − √(1−ᾱ_t) ε̂)/√ᾱ_t`, decode with the VAE (gradients through the "on" branch):

`L = L_CS + λ_AU Σ_{k∈S} max(0, τ − AU_k(x̂_on))² + λ_id (1 − cos φ(x̂_on), φ(x̂_off)) + λ_attr ‖s(x̂_on) − s(x̂_off)‖²
      + λ_bg LPIPS_out(x̂_on, x̂_off) + λ_col ‖c̄_face(x̂_on) − c̄_face(x̂_off)‖²`

Target wording c₊: "angry" for anger, "weeping, sorrowful" for sadness (the best of 12 wordings on validation; SD1.5
hardly changes the face for "sad").

S = {AU4, AU5, AU17} for anger, {AU1, AU4, AU15} for sadness; the AU term only acts when s > 0. φ = ArcFace
IR101, s = ResNet-18 on CelebA (Young, Male, Gray_Hair, Receding_Hairline, No_Beard), LPIPS-VGG outside the face
mask, c̄_face = mean face colour (added after observing skin-tone shifts, not in the proposal). λ are set so that
every term's gradient on the LoRA has the same norm as L_CS's (Section 4.4).

### 3.3 Face-only slider `g(t)·M`
Global changes (lighting, clothes, hair, black-and-white) are decided in the first denoising steps, which the late-t
x̂₀ terms never see. We therefore apply the slider as `s·g(t)·M ⊙ ΔLoRA`:
- **Time gate g(t):** a fixed step gate — the slider is off for the first 5 of 25 inference steps (t > 800) and on
  afterwards. The same gate is used in training (slider off for the first 20% of the partial-denoising steps of
  L_CS), which makes the trained slider stronger at a given scale. A learned per-timestep weight was planned but
  not implemented; the fixed gate is what we report.
- **Face mask M:** a SegFormer face parser (CelebAMask-HQ) on the same-seed neutral reference gives the face parts
  without hair; the mask is dilated (8 px) and blurred (15 px). M is resized to each attention resolution of the
  UNet and multiplies the LoRA update token by token, so the slider has (almost) no effect outside the face (two-pass
  generation: the neutral reference is generated first to compute M).
- In validation, the gate alone gives most of the gain (identity 0.38 → 0.60, outside change 0.43 → 0.13); the mask
  alone is weak because pose and framing are still changing early, but with the gate it removes the remaining
  outside change (`docs/findings/2026-11-25-face-mask-and-gate.md`).
Masked mixing (training-free baseline, Section 4.3) uses the same M with the emotion prompt instead of a slider.

## 4. Experimental setup

### 4.1 Protocol
SD1.5, 25 steps, CFG 7.5, 512 px, bfloat16 (float16 produced random NaN images on our GPU). Prompt "Photorealistic
studio head-and-shoulders portrait of a {25,45,65}-year-old {woman, man}, {emotion} facial expression, …".
Validation seeds 2000–2019 (all tuning), test seeds 1000–1029 (final numbers), training seeds ≥ 10000 with ages
outside {25, 45, 65}. Every image is compared with the same-seed neutral image.

### 4.2 Metrics (test models never used in training)
Age: ViT age classifier (expected 10-year bin; Δ vs. reference, 95 % bootstrap CI, sign test). Expression:
ViT expression classifier (recognition, target probability). Identity: FaceNet (VGGFace2) cosine. Outside-face
change: LPIPS-Alex outside the face mask. Style: black-and-white switch, hair colour ΔE, face position, skin ΔE.
AUs: LibreFace (also in training — reported as such). Second test models: FairFace ViT (age) and HSEmotion
(expression, AffectNet). [TODO: human study]

### 4.3 Baselines
Emotion word in the prompt ("calm" / "happy" controls), neutral prompt for the first k = 5 steps, vanilla text
Concept Sliders with and without kept words, image-based Concept Slider (KDEF), training-free masked mixing (emotion prompt only inside M).

### 4.4 Training details
1000 steps, AdamW lr 2e-4, batch 1, η = 4, rank 4, α = 1. RTX 3070 Laptop (vanilla text slider 68 min, 2.2 GB;
image slider 9 min) and Colab L4. λ: gradient-norm matching — AU 3e-4, identity 6e-3, attributes 0.023,
LPIPS-out 0.065, face colour 3.5 (docs/findings/2026-11-25-loss-terms-and-kdef.md).

## 5. Results

### 5.1 Baselines (val, 120 pairs per row)
| method | Δ age bin | recognized | identity | LPIPS out | B/W | skin ΔE |
|---|---|---|---|---|---|---|
| prompt "angry" | +0.30* | 34 % | 0.64 | 0.20 | 8 % | 8.3 |
| angry slider (kept words) @1.0 / 1.5 | +0.48* / +0.53* | 30 / 50 % | 0.48 / 0.38 | 0.33 / 0.43 | 13 % | 14.2 / 20.3 |
| angry slider (no kept words) @1.0 / 1.5 | +0.23* / +0.00 | 28 / 62 % | 0.53 / 0.32 | 0.32 / 0.40 | 5 / 3 % | 10.6 / 15.0 |
| prompt "sad" | +0.26* | 6 % | 0.75 | 0.16 | 13 % | 7.6 |
| text sad slider @1.5 | −0.22 | 8 % | 0.36 | 0.50 | 19 % | 17.6 |
| KDEF image sad slider @1.5 / 2.0 | +0.15 / −0.96 | 41 / 54 % | 0.29 / 0.08 | 0.49 / 0.64 | 3 / 0 % | 28.5 / 50.4 |

On the 120-portrait validation split, the CREMA-D sad slider reached a maximum mean ViT sadness probability of 0.043 across four scales (target 0.60). At scale 2, ViT labeled 4/120 portraits sad and HSEmotion labeled 9/120 sad, with agreement on 3/120. Its identity cosine was 0.791 versus 0.735 for the sad prompt. The low expression strength limits interpretation of this preservation difference. [Validation results and paired examples](../findings/2026-11-26-crema-sad-validation.md)

### 5.2 Our method (validation, used for design decisions)
Method A (AU + identity + LPIPS-out + face colour, no attribute term), validation seeds, 120 pairs:
- **Sad:** 63% recognized at scale 2.0 with Δage +0.00 [−0.23, 0.23] and identity 0.24, vs. the KDEF image slider
  41% at 1.5 (same identity 0.24) and 50% at 2.0 (broken images, identity 0.05). The text sad slider alone: ≤ 8%.
- **Angry:** no gain over the vanilla slider (40% vs. 52% recognized at 1.5, same age shift +0.45 / +0.47, same
  identity). Global changes (lighting, clothes, hair, B/W) are made at early denoising steps, which our late-t x̂₀
  terms do not see → motivates g(t) (§3.3). See `docs/findings/2026-11-25-method-A-validation.md`.
### 5.3 Ablations
Test split, angry @2.0, full method = ours with g·M (64% recognized, Δage +0.12 [0.03, 0.20], identity 0.58).
`docs/findings/2026-11-25-test-ablations.md`.

| Removed | Recognized | Δage [95% CI] | Identity | LPIPS-out | Skin ΔE |
|---|---|---|---|---|---|
| — (full) | 64% | +0.12 [0.03, 0.20] | 0.58 | 0.08 | 4.2 |
| mask M | 71% | +0.16 [0.07, 0.25] | 0.51 | 0.14 | 5.3 |
| gate g(t) | 38% | +0.26 [0.14, 0.37] | 0.47 | 0.28 | 15.2 |
| g and M | 41% | +0.27 [0.10, 0.42] | 0.27 | 0.49 | 25.4 |
| attributes | 66% | +0.21 [0.13, 0.30] | 0.62 | 0.08 | 3.9 |
| au | 17% | −0.05 [−0.13, 0.02] | 0.75 | 0.07 | 3.5 |
| identity | 64% | +0.10 [−0.04, 0.22] | 0.44 | 0.11 | 4.5 |
| lpips_outside | 68% | +0.12 [0.04, 0.19] | 0.61 | 0.09 | 4.0 |
| face_color | 62% | +0.13 [0.06, 0.21] | 0.59 | 0.08 | 6.1 |
| all loss terms (Concept Slider + g·M) | 64% | +0.34 [0.25, 0.43] | 0.57 | 0.10 | 6.1 |

The gate is the largest component; the attribute term removes the aging; the AU term carries the expression; the
identity and colour terms each protect their own measure; lpips_outside is redundant once M is used.
One training seed per row.

Validation (earlier):
- Full method vs. method A (no attribute term), both gated, angry @2.0: Δage +0.21 vs. +0.42 at 53% / 58%
  recognition → the attribute term removes the aging. `docs/findings/2026-11-25-full-method-with-gate.md`.
- Inference-time gate (slider off for the first 5 of 25 steps), vanilla angry @1.5: recognized 48% vs. 50%,
  identity 0.60 vs. 0.38, LPIPS-out 0.13 vs. 0.43, skin ΔE 4.6 vs. 20.3, Δage +0.37 vs. +0.53 (prompt +0.30).
  Known trick (Concept Sliders) → baseline row "vanilla + gate". `docs/findings/2026-11-25-inference-time-gate.md`.
### 5.4 Test-set results at matched expression strength (D13)
Angry (180 pairs, scales fixed on validation): at 64% recognition, Δage +0.12 [0.03, 0.20] (ours + g·M) vs.
+0.34 [0.25, 0.43] (Concept Slider + g·M); original Concept Slider @1.5: +0.44 at 54%, identity 0.35 vs. ours 0.67.
Prompt "angry": +0.28 at 34%. See `docs/findings/2026-11-25-test-angry.md`.

Sad (180 pairs; slider and scale chosen on validation by a fixed rule, one test run). "Ours" is the text slider with
"weeping, sorrowful" + g·M; "KDEF + loss" is our earlier, ungated slider.

| method | recognized ViT / HSEmotion | identity | Δage ViT | Δage FairFace | LPIPS out | skin ΔE |
|---|---|---|---|---|---|---|
| prompt "sad" | 9 / 11 % | 0.71 | +0.21 [0.14, 0.29] | +0.17 [0.10, 0.24] | 0.18 | 7.7 |
| KDEF image slider @1.5 | 29 / 66 % | 0.27 | +0.14 [−0.01, 0.27] | −0.05 [−0.16, 0.05] | 0.48 | 27.7 |
| KDEF + loss @2 | 60 / 64 % | 0.24 | −0.15 [−0.34, 0.03] | −0.26 [−0.39, −0.13] | 0.53 | 32.4 |
| **ours @2.25** | 53 / 57 % | 0.64 | +0.17 [0.07, 0.26] | +0.09 [0.01, 0.16] | 0.09 | 4.3 |

Effect of our loss: a plain Concept Slider with the same wording, gate and mask, both drawn on the same GPU.

| method | recognized (mean) | identity | Δage ViT | Δage FairFace | skin ΔE |
|---|---|---|---|---|---|
| **ours @2.25** | 56 % | 0.63 | +0.16 [0.05, 0.26] | +0.06 [−0.01, 0.13] | 4.5 |
| Concept Slider + g·M @1.5 (matched sadness) | 57 % | 0.64 | +0.49 [0.40, 0.59] | +0.28 [0.21, 0.35] | 5.2 |
| Concept Slider + g·M @2.25 (same scale) | 67 % | 0.48 | +0.51 [0.37, 0.66] | +0.21 [0.11, 0.31] | 7.5 |

At matched sadness the paired difference in Δage is −0.33 [−0.44, −0.25] (ViT) and −0.21 [−0.28, −0.16] (FairFace), with
the same identity. The wording produces the sadness; our loss removes about two thirds of the aging, as for anger.
`docs/findings/2026-12-23-sad-search.md`.

Earlier sad slider (KDEF + loss, called "our slider" in the next two paragraphs): @2.0 60% recognized vs. KDEF slider @1.5 29%, identity 0.24 vs. 0.27, Δage −0.15 (n.s.) vs. +0.14; skin ΔE 32 vs. 28 (limitation).
On the same test images, a second classifier (HSEmotion) recognized sadness in 19/180 prompt outputs,
118/180 KDEF slider outputs and 116/180 outputs of our slider. Both classifiers found substantially
more sadness with either slider than with the prompt. The ranking of the two sliders depends on the
classifier. [Independent sadness evaluation](../findings/2026-11-25-sad-hsemotion.md).

We also evaluated a post-processing step that transfers the sad slider's expression onto the
neutral portrait. On 154 common test pairs, inner-face transfer raised mean FaceNet similarity
from 0.246 to 0.415. Across all 180 outputs, skin colour change fell from 32.4 to 4.6, while
ViT sadness recognition fell from 60.0% to 43.3% and HSEmotion recognition from 64.4% to
50.6%. The transfer returned the neutral reference on 20 pairs with missing landmarks.
[Expression transfer experiment](../findings/2026-11-25-sad-expression-transfer.md).

**Second test models (#2).** FairFace age / HSEmotion expression, neither used in training. Angry: ours g·M @2
Δage +0.00 [−0.06, 0.06] vs. +0.18 [0.12, 0.24] for Concept Slider + g·M and +0.18 for the Concept Slider; anger
recognized 76% vs. 79% / 78% (HSEmotion). Same ranking as with the ViT models. Sad: our earlier KDEF-based slider −0.26 (FairFace), KDEF
slider −0.05; HSEmotion recognizes KDEF sad more often (66%) than the ViT (29%), so the sad strength gap depends on
the classifier. `docs/findings/2026-11-26-second-models-happy-maskedmix.md`.

**Masked mixing (training-free baseline).** Emotion prompt only inside the face mask (k = 0 or 5 neutral steps):
identity 0.74–0.93 but anger only 37–38% recognized and Δage +0.17/+0.18 (ViT), sad ≤ 8%.

**Happy sanity check.** Happy does not age faces with the prompt, the Concept Slider or ours (all |Δage| ≤ 0.11);
ours g·M @2: 70% recognized (Concept Slider 93%), identity 0.80 vs. 0.34, skin ΔE 2.5 vs. 22.5 — no tuning for happy.

### 5.5 Human study [TODO #8]

## 6. Limitations
- Classifiers as judges: the age classifier is unreliable on extreme expressions; AU model is also in training.
- Haar-box crops instead of landmark alignment for ArcFace / LibreFace.
- KDEF actors are 20–30-year-old Swedes; the image slider learns their look (Section 5.1).
- Sadness: still read as angry in 12% (ViT) / 30% (HSEmotion) of the test images, because the slider mostly lowers the
  brow and hardly moves the mouth corners; eyes are often closed; HSEmotion recognizes only 7% of the young men. A
  small age shift remains (+0.17 ViT, +0.09 FairFace), not clearly smaller than the prompt's.
- Aging is reduced, not removed: under the ViT age model the remaining shift is still significant (+0.12).
- One training seed per slider; the ablation rows are single runs. The happy slider uses the anger settings without
  tuning. g(t) is a fixed step gate, not learned.

## 7. Conclusion (draft)
Emotion sliders for SD1.5 age faces because nothing in their objective looks at age. Supervising the decoded
clean-image estimate with an action-unit term and identity / attribute / outside-face / colour preservation terms,
and restricting the slider to late steps and the face, keeps anger as recognizable as a gated Concept Slider while
reducing the age shift by about two thirds (ViT) or to zero (FairFace), with similar identity. The same recipe
transfers to happiness without tuning. Sadness needs a wording the model can draw: with
"weeping, sorrowful" the same method reaches 55% mean recognition and keeps identity and skin colour, unlike the
KDEF-based sliders. At matched sadness our loss again removes about two thirds of the age shift; a small shift and
some confusion with anger remain. [TODO: human study result]

## Data and code
Code: this repository (PyTorch). Data: SD1.5 generated portraits (our protocol, `configs/test_protocol.yaml`);
CelebA (https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html, via `tpremoli/CelebA-attrs`); KDEF (Lundqvist, Flykt &
Öhman 1998, https://kdef.se — no KDEF images are shown or redistributed); model cards: nateraw/vit-age-classifier,
trpakov/vit-face-expression, jonathandinu/face-parsing, minchul/cvlface_arcface_ir101_webface4m, LibreFace,
facenet-pytorch.
