# Switching the slider off for the first 5 steps keeps the photo and the expression
- **Who / date:** Hüsnü (local RTX 3070, ~15 min), 2026-11-25
- **Code:** `python -m emoslider.generate ... --method slider --slider-start N` (new flag: slider multiplier 0 for the
  first N of 25 steps, then the scale; metadata column `k` = N). Local validation folder, 120 pairs per row.
- **Grid:** `grid_val_angry_gate.png` (Drive `results/`, seeds 2003 and 2011).

| angry, scale 1.5 | Δ age bin [CI] | recognized | P(angry) | identity cos | LPIPS outside | skin ΔE | hair ΔE | B/W switch | ΔAU4 |
|---|---|---|---|---|---|---|---|---|---|
| prompt "angry" | +0.30 [0.21, 0.39] | 34% | 0.36 | 0.64 | 0.20 | 8.3 | 9.5 | 8% | 1.34 |
| vanilla slider (all 25 steps) | +0.53 [0.36, 0.73] | 50% | 0.55 | 0.38 | 0.43 | 20.3 | 18.6 | 13% | 1.84 |
| **slider from step 5** | +0.37 [0.23, 0.50] | **48%** | 0.53 | **0.60** | **0.13** | **4.6** | 8.5 | **1%** | 1.75 |
| slider from step 8 | +0.38 [0.28, 0.50] | 41% | 0.41 | 0.76 | 0.07 | 2.8 | 5.1 | 0% | 1.53 |

**Takeaway:** almost the same expression strength (48% vs. 50%) while identity goes 0.38 → 0.60, the change
outside the face drops 3× (LPIPS 0.43 → 0.13), skin colour change 20 → 4.6, and B/W switches disappear. In the grid
the pose, clothes, background and lighting stay those of the reference — only the face changes. This confirms the
method-A finding: the unwanted global changes come from the early (high-noise) steps.
**Aging is not solved by the gate** (+0.37 vs. prompt +0.30): it is made in the face itself (wrinkles), so this is
still the job of the attribute / identity terms.

Notes
- Starting the slider after some steps is already used in the Concept Sliders paper for structure preservation, so
  the gate on its own is a **baseline / component**, not our contribution; our contribution is the gate during
  **training** (x̂ terms + g(t)·M) and the attribute terms. Report it as "vanilla + gate" in the ablation table.
- Queued on Colab: `09_eval_val_gate5.sh` — the same gate for vanilla / ours (A, au3, full) / KDEF slider in
  `val_colab`, so every method can be compared with and without the gate.
