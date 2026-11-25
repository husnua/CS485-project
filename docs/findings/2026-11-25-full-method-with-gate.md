# Full method + gate: at matched anger, half the aging of the gated vanilla slider
- **Who / date:** Hüsnü (Colab L4, job `09_eval_val_gate5.sh`), 2026-11-25
- **Setup:** every slider used with `--slider-start 5` (off for the first 5 of 25 steps; sliders themselves trained
  without the gate). Same `val_colab` folder and references as the earlier rows, 120 pairs per row.
- **Grid:** `grid_val_angry_full_g5.png` (Drive `results/`, seeds 2003 and 2011).

## Angry

| method (all gated, g5) | Δ age bin [CI] | recognized | identity cos | LPIPS outside | skin ΔE | ΔAU4 |
|---|---|---|---|---|---|---|
| prompt "angry" (no slider) | +0.24 [0.12, 0.35] | 35% | 0.62 | 0.21 | 8.9 | 1.43 |
| vanilla slider, ungated @1.5 | +0.47 [0.29, 0.67] | 52% | 0.35 | 0.46 | 19.9 | 1.91 |
| vanilla + g5 @1.5 | +0.46 [0.33, 0.58] | 57% | 0.60 | 0.16 | 5.4 | 1.89 |
| vanilla + g5 @2.0 | +0.50 [0.35, 0.67] | 67% | 0.46 | 0.19 | 6.5 | 2.03 |
| ours A (no attribute term) + g5 @2.0 | +0.42 [0.29, 0.56] | 58% | 0.57 | 0.15 | 5.4 | 2.28 |
| **ours full + g5 @2.0** | **+0.21 [0.12, 0.32]** | 53% | **0.61** | 0.16 | 5.6 | 2.22 |
| ours full + g5 @1.5 | +0.14 [0.08, 0.22] | 28% | 0.74 | 0.12 | 4.2 | 1.88 |

**Takeaway:** at about the same anger recognition (53% vs. 57%), the full method gives **less than half the age shift
of the gated vanilla slider (+0.21 vs. +0.46, CIs do not overlap)** — even slightly below the plain "angry" prompt
(+0.24) while being much more recognisably angry (53% vs. 35%) — with the same identity and outside-face scores.
Without the attribute term (method A) the age shift stays high (+0.42) → the **CelebA attribute term is what removes
the aging**, and the gate is what removes the global changes (without the gate the same model only traded strength
for age, see the method-A note). In the grid the full method keeps hair colour / skin smoothness closer to the
reference; wrinkles from frowning remain.

## Sad (gate weakens all sad sliders)

| method (g5) | Δ age bin [CI] | recognized | identity cos | LPIPS outside | skin ΔE |
|---|---|---|---|---|---|
| KDEF image slider + g5 @2.0 | −0.10 [−0.34, 0.12] | 44% | 0.22 | 0.38 | 21.2 |
| ours A + g5 @2.0 / @2.5 | +0.12 / −0.42 | 18% / 42% | 0.54 / 0.28 | 0.25 / 0.38 | 12.1 / 22.1 |
| ours A_au3 + g5 @2.0 | +0.35 [0.21, 0.49] | 48% | 0.43 | 0.27 | 13.8 |
| ours full + g5 @2.0 / @2.5 | +0.15 / −0.55 | 13% / 36% | 0.61 / 0.32 | 0.23 / 0.36 | 9.9 / 20.0 |

For sad the gate costs a lot of strength (the image slider was trained over all t); at 2.5 images start to break
(negative age bins = broken faces, like the ungated KDEF slider at 2.0). The gated training run (`new_sad_g`, job 10,
image slider trained only for t ≤ 800) should fix this — wait for job 11.

## Next
- Job 10/11: sliders **trained** with the gate (`new_*_g`) + gate·mask rows.
- Then the test split at matched recognition (D13) for: prompt, vanilla, vanilla + g(t)·M, ours.
