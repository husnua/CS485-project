# TEST: second test models, happy sanity check, masked-mixing baseline (2026-11-26)

Test split (seeds 1000–1029, 180 pairs per row). Colab jobs 20–22; numbers from Drive `test_colab/pooled.csv`.

## Second test models (issue #2, D6)
Age 2 = FairFace ViT (`dima806/fairface_age_image_detection`, same decade bins). Expression 2 = HSEmotion
EfficientNet-B0, AffectNet (`hsemotion-onnx`, `enet_b0_8_best_vgaf`). Neither is used in training.

| Row (angry) | Δage ViT [95% CI] | Δage FairFace [95% CI] | Recognized ViT / HSEmotion | Identity |
|---|---|---|---|---|
| **Ours g·M @2** | +0.12 [0.03, 0.20] | **+0.00** [−0.06, 0.06] | 64% / 76% | 0.58 |
| Concept Slider + g·M @2 | +0.34 [0.25, 0.43] | +0.18 [0.12, 0.24] | 64% / 79% | 0.57 |
| Concept Slider @1.5 | +0.44 [0.26, 0.62] | +0.18 [0.06, 0.31] | 54% / 78% | 0.35 |
| Prompt "angry" | +0.28 [0.20, 0.37] | +0.18 [0.11, 0.25] | 34% / 59% | 0.63 |
| Ours − attributes @2 | +0.21 [0.13, 0.29] | +0.09 [0.03, 0.15] | 66% / 79% | 0.62 |

| Row (sad) | Δage ViT | Δage FairFace | Recognized ViT / HSEmotion | Identity |
|---|---|---|---|---|
| Ours A @2 | −0.15 [−0.33, 0.03] | −0.26 [−0.39, −0.13] | 60% / 64% | 0.24 |
| KDEF image slider @1.5 | +0.14 [−0.01, 0.27] | −0.05 [−0.16, 0.05] | 29% / 66% | 0.27 |
| Prompt "sad" | +0.21 [0.14, 0.29] | +0.17 [0.10, 0.24] | 9% / 11% | 0.71 |

- FairFace gives smaller absolute shifts than the ViT, but the **ranking is the same**: ours is the only angry row
  whose CI covers 0; every baseline ages faces. HSEmotion recognizes anger at the same level for ours and the
  baselines, so the age gain is not bought with a weaker expression.
- HSEmotion recognizes the KDEF sad slider much more often (66%) than the ViT (29%), so the sad expression-strength
  gap between ours and KDEF depends on the classifier; report both.
- The ablation conclusions hold under FairFace (attribute term: +0.00 → +0.09 without it).

## Happy sanity check (proposal §IV)
`vanilla_happy` (Concept Slider) vs. `new_happy_g` (our full gated method, AU6+12, λ from angry, no tuning), g·M.

| Row | Δage ViT | Δage FairFace | Recognized ViT / HSEmotion | Identity | LPIPS-out | Skin ΔE |
|---|---|---|---|---|---|---|
| Prompt "happy" | +0.02 [−0.07, 0.09] | +0.02 | 77% / 83% | 0.68 | 0.19 | 7.0 |
| Concept Slider @1.5 | +0.00 [−0.09, 0.09] | −0.06 | 94% / 94% | 0.42 | 0.43 | 18.8 |
| Concept Slider @2 | −0.11 [−0.21, −0.01] | −0.12 | 93% / 93% | 0.34 | 0.48 | 22.5 |
| Ours g·M @1.5 | −0.03 [−0.11, 0.03] | −0.02 | 60% / 61% | 0.84 | 0.04 | 2.2 |
| Ours g·M @2 | +0.03 [−0.02, 0.08] | +0.01 | 70% / 76% | 0.80 | 0.05 | 2.5 |

- Happy does not age faces with any method (as in the pilot), and **our changes do not make it age**.
- Ours keeps identity and background far better (0.80 vs. 0.34; LPIPS-out 0.05 vs. 0.48) but gives a weaker smile
  at the same scale (70% vs. 93%). No λ/scale tuning was done for happy; a higher scale would likely close the gap.

## Masked-mixing baseline (training-free, #6)
`generate --method masked_mix --k K`: neutral prompt for the first K steps, then the emotion prompt, and after each
step the latents outside the reference's face mask are reset to the neutral trajectory (blended-latent style).

| Row | Δage ViT | Δage FairFace | Recognized ViT / HSEmotion | Identity |
|---|---|---|---|---|
| masked_mix k=0, angry | +0.17 [0.08, 0.25] | +0.14 | 37% / 62% | 0.74 |
| masked_mix k=5, angry | +0.18 [0.13, 0.23] | +0.14 | 38% / 59% | 0.83 |
| masked_mix k=0, sad | +0.11 [0.04, 0.17] | +0.11 | 8% / 12% | 0.87 |
| masked_mix k=5, sad | +0.08 [−0.01, 0.15] | +0.06 | 4% / 11% | 0.93 |

- Masking alone keeps identity but inherits the prompt's weak expression (angry 38%, sad ≤ 8%) and still ages
  faces (+0.14 FairFace). A learned slider is needed for a strong expression without aging.

## Notes
- Job 22 ran twice in parallel (the first Colab runtime stayed alive after the browser showed "reconnect"), so
  `metadata.csv` got duplicate rows; `evaluate.py` now de-duplicates paths. Drive also made `… (1).png` conflict copies,
  which are not in the metadata and are ignored. The final evaluate ran locally on the Drive folder.
