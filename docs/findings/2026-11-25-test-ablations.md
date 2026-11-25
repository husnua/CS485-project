# TEST ablations, angry: gate, mask, each loss term (2026-11-25)

**Setup.** Test split (seeds 1000–1029, 180 pairs per row), angry, scale 2.0. Full method = `new_angry_g` (all five
x̂₀ terms, trained with `slider_start_frac 0.2`) used with gate `--slider-start 5` and `--face-mask` (g·M).
"− gate" uses `new_angry` (same loss, trained without gate, no inference gate). Leave-one-out sliders:
`configs/sliders/new_angry_g_no_{attr,au,id,lpips,color}.yaml`, identical except one term removed, each evaluated
with g·M @2.0. Colab jobs 14–19; results in Drive `test_colab/` (pooled.csv). No tuning on test.

| Row | Recognized | Δage [95% CI] | Identity | LPIPS-out | Skin ΔE | ΔAU4 |
|---|---|---|---|---|---|---|
| **Ours g·M (full)** | 64% | **+0.12** [0.03, 0.20] | 0.58 | 0.08 | 4.2 | 2.38 |
| − mask (g only) | 71% | +0.16 [0.07, 0.25] | 0.51 | 0.14 | 5.3 | 2.35 |
| − gate (M only) | 38% | +0.26 [0.14, 0.37] | 0.47 | 0.28 | 15.2 | 2.18 |
| − gate − mask | 41% | +0.27 [0.10, 0.42] | 0.27 | 0.49 | 25.4 | 1.57 |
| − attributes | 66% | +0.21 [0.13, 0.30] | 0.62 | 0.08 | 3.9 | 2.45 |
| − au | 17% | −0.05 [−0.13, 0.02] | 0.75 | 0.07 | 3.5 | 0.29 |
| − identity | 64% | +0.10 [−0.04, 0.22] | 0.44 | 0.11 | 4.5 | 2.00 |
| − lpips_outside | 68% | +0.12 [0.04, 0.19] | 0.61 | 0.09 | 4.0 | 2.38 |
| − face_color | 62% | +0.13 [0.06, 0.21] | 0.59 | 0.08 | 6.1 | 2.39 |
| *Concept Slider + g·M (no new loss)* | 64% | +0.34 [0.25, 0.43] | 0.57 | 0.10 | 6.1 | 2.04 |

**Findings.**
- **Gate g(t) is the largest single component.** Without it recognition drops 64% → 38%, identity 0.58 → 0.47,
  skin ΔE 4 → 15 and aging doubles. Global (colour, layout) changes come from the early steps.
- **Mask M** mainly keeps the background fixed (LPIPS-out 0.14 → 0.08) and raises identity; its effect on age is
  within the CI.
- **Attribute term = the anti-aging term.** Removing it keeps the expression (66%) but Δage rises +0.12 → +0.21.
- **AU term carries the expression.** Without it the slider barely changes the face (17%, ΔAU4 0.29); the zero age
  shift is then trivially explained by no expression.
- **Identity term** keeps identity (0.58 vs. 0.44 without it); no effect on age.
- **face_color** keeps skin colour (ΔE 4.2 vs. 6.1 without it); small.
- **lpips_outside is redundant once M is used**: removing it changes nothing. Report it honestly; it could be dropped.
- Each remaining term has one distinct job, so the loss is not a single lucky knob.

Caveat: one training seed per ablation; differences of a few points in recognition are within run-to-run noise.
