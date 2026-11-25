# Gate + face mask (g(t)·M at inference): stronger anger than vanilla with identity 0.58 and almost no outside change
- **Who / date:** Hüsnü (local RTX 3070, ~20 min), 2026-11-25
- **Code:** `generate --face-mask` (new: slider only inside the soft face mask M of the same-seed reference, SegFormer
  parser, face parts without hair, dilated + blurred) and `--slider-start 5`. Local validation folder, 120 pairs/row.
- **Grid:** `grid_val_angry_mask.png` (Drive `results/`, seeds 2003 and 2011).

| angry (vanilla slider weights) | Δ age bin [CI] | recognized | identity cos | LPIPS outside | skin ΔE | hair ΔE | B/W switch | ΔAU4 |
|---|---|---|---|---|---|---|---|---|
| prompt "angry" | +0.30 [0.21, 0.40] | 34% | 0.64 | 0.20 | 8.3 | 9.5 | 8% | 1.34 |
| slider @1.5 | +0.53 [0.35, 0.72] | 50% | 0.38 | 0.43 | 20.3 | 18.6 | 13% | 1.84 |
| M only @1.5 | +0.49 [0.35, 0.65] | 45% | 0.51 | 0.26 | 14.7 | 13.9 | 7% | 1.72 |
| g5 only @1.5 | +0.37 [0.23, 0.50] | 48% | 0.60 | 0.13 | 4.6 | 8.5 | 1% | 1.75 |
| g5 + M @1.5 | +0.35 [0.24, 0.46] | 44% | **0.69** | **0.07** | 4.1 | 5.7 | 0% | 1.50 |
| **g5 + M @2.0** | +0.40 [0.27, 0.54] | **65%** | 0.58 | 0.09 | 5.5 | 7.6 | 0% | 1.85 |

**Takeaway**
- The gate does most of the work; the mask alone is weak (at early steps the whole layout is still being decided,
  so a face mask from the reference cannot stop pose / framing changes — grid rows 1–6).
- Gate + mask together: at scale 2.0 the slider is **stronger than vanilla at 1.5 (65% vs. 50%)** while identity
  stays 0.58 (vs. 0.38), outside change is 5× smaller, skin colour and B/W are kept; glasses and earrings stay.
- **Aging remains** (+0.35 to +0.40 vs. prompt +0.30): it is inside the face. That is what the attribute / identity
  terms of the new loss are for → the trained full method + gate (Colab jobs 10/11) is the real test.
- For the report: "vanilla + g(t)·M at inference" is a strong baseline row; our method must beat it on Δage at
  matched recognition (D13).
