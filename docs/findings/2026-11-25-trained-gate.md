# Training with the gate (Stage 5 v1): best angry slider so far; sad still open
- **Who / date:** Hüsnü (Colab L4, jobs 10/11), 2026-11-25
- **Configs:** `configs/sliders/new_angry_g.yaml` (full loss + `slider_start_frac: 0.2`), `new_sad_g.yaml`
  (full loss, image slider trained only for t ≤ 800). Used with `--slider-start 5` (g) and `--face-mask` (gM).
- **Grid:** `grid_val_angry_trained_gate.png` (Drive `results/`, seeds 2003 and 2011). Validation, 120 pairs/row.

## Angry — matched-recognition pairs

| method | Δ age bin [CI] | recognized | identity cos | LPIPS outside | skin ΔE | ΔAU4 |
|---|---|---|---|---|---|---|
| prompt "angry" | +0.24 [0.13, 0.36] | 35% | 0.62 | 0.21 | 8.9 | 1.43 |
| vanilla @1.5 (Concept Slider) | +0.47 [0.29, 0.67] | 52% | 0.35 | 0.46 | 19.9 | 1.91 |
| vanilla + g5 @1.5 | +0.46 [0.34, 0.59] | 57% | 0.60 | 0.16 | 5.4 | 1.89 |
| **ours (trained with gate) + g @1.5** | **+0.22 [0.12, 0.35]** | 51% | **0.67** | 0.12 | 4.3 | 2.27 |
| vanilla + g5·M @2.0 | +0.36 [0.23, 0.48] | 64% | 0.55 | 0.12 | 5.6 | 1.95 |
| **ours + g·M @2.0** | **+0.16 [0.05, 0.28]** | 64% | 0.56 | **0.10** | 4.3 | 2.32 |
| ours + g @2.0 | +0.20 [0.10, 0.31] | 70% | 0.50 | 0.16 | 5.5 | 2.27 |
| (ours trained without gate, used with g5 @2.0) | +0.21 [0.11, 0.32] | 53% | 0.61 | 0.16 | 5.6 | 2.22 |

**Takeaway:** training with the gate makes the slider stronger at the same scale (51% at 1.5 vs. 28% for the
ungated-trained model under the gate) with the same low aging. At identical recognition (64%) our slider with g·M
ages faces **+0.16 vs. +0.36** for the vanilla slider with the same g·M, and vs. +0.47 for the plain Concept Slider
at 52%. Identity and outside-face change are equal or better. In the grid, ours keeps hair and face shape of the
reference; the vanilla slider adds deeper wrinkles and (ungated) changes lighting / clothes / hair.

## Sad — still open

| method | Δ age bin [CI] | recognized | identity cos | LPIPS outside | skin ΔE |
|---|---|---|---|---|---|
| KDEF image slider @1.5 (ungated) | +0.05 [−0.18, 0.26] | 41% | 0.24 | 0.52 | 29.0 |
| ours A @2.0 (ungated, no attribute term) | +0.00 [−0.22, 0.24] | **63%** | 0.24 | 0.57 | 35.4 |
| ours trained with gate (new_sad_g) + g @2.0 / @2.5 | +0.02 / −0.92 (broken) | 16% / 30% | 0.47 / 0.18 | 0.28 / 0.48 | 13.2 / 21.9 |
| ours + g·M @2.0 | +0.24 [0.15, 0.33] | 13% | 0.58 | 0.14 | 7.1 |
| KDEF image slider + g5·M @2.0 | +0.32 [0.18, 0.47] | 27% | 0.38 | 0.20 | 14.6 |

Sad expressions need the early steps (the KDEF slider changes face shape / head pose there) — gating removes most of
the effect, and scales above 2 break the image. For the report the sad method is **ours A, ungated, scale ~2**
(63% vs. 41% for the KDEF slider at the same identity, no age shift), with its weak points (skin colour, identity)
stated honestly. Possible fix if time allows: a softer gate (start at step 2–3) or a learned g(t).

## Test split (queued on Colab, jobs 12/13)
Scales picked here on validation to match recognition (D13): angry — vanilla @1.5 vs. ours g @1.5; vanilla g5·M @2
vs. ours g·M @2; sad — KDEF @1.5 vs. ours A @1.75 / @2.
