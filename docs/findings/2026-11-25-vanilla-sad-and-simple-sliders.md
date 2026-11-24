# Vanilla sad slider fails; angry slider without kept words (validation seeds)
- **Who / date:** Hüsnü, 2026-11-25
- **Configs:** `configs/sliders/vanilla_sad.yaml` (muscle-description positive prompt, templated = with age/gender
  words, RTX 3070), `configs/sliders/vanilla_angry_simple.yaml` ("a photo of a person, angry facial expression",
  no age/gender words, trained on Colab L4). Both 1000 steps, η=4, rank 4, bf16.
- **Setup:** validation seeds 2000–2019 × 6 cells = 120 pairs per row, same references as
  `2026-11-24-vanilla-angry-slider.md`. Images: `C:/Users/husnu/cs485_outputs/val`, grids on Drive `results/`.

## Result

| method | Δ age bin [95% CI] | older / younger | recognized | P(target) | identity cos | LPIPS outside | → B/W | hair ΔE |
|---|---|---|---|---|---|---|---|---|
| prompt "angry" | +0.30 [0.21, 0.40] | 38 / 6 | 34% | 0.36 | 0.64 | 0.20 | 8% | 9.5 |
| angry, kept words @1.0 | +0.48 [0.34, 0.63] | 41 / 6 | 30% | 0.34 | 0.48 | 0.33 | 13% | 15.8 |
| angry, kept words @1.5 | +0.53 [0.35, 0.72] | 40 / 10 | 50% | 0.55 | 0.38 | 0.43 | 13% | 18.6 |
| angry, **no** kept words @1.0 | +0.23 [0.13, 0.35] | 32 / 11 | 28% | 0.33 | 0.53 | 0.32 | 5% | 15.7 |
| angry, **no** kept words @1.5 | +0.00 [−0.16, 0.16] | 27 / 27 | **62%** | 0.67 | 0.32 | 0.40 | 3% | 18.8 |
| prompt "sad" | +0.26 [0.18, 0.34] | 34 / 6 | 6% | 0.07 | 0.75 | 0.16 | 13% | 8.3 |
| sad slider @0.5 | +0.01 [−0.08, 0.10] | 19 / 16 | 2% | 0.01 | 0.66 | 0.26 | 10% | 12.6 |
| sad slider @1.0 | −0.06 [−0.20, 0.06] | 21 / 22 | 4% | 0.05 | 0.50 | 0.40 | 13% | 17.1 |
| sad slider @1.5 | −0.22 [−0.40, −0.06] | 17 / 24 | 8% | 0.09 | 0.36 | 0.50 | 19% | 23.5 |

Grids (4 fixed rows; seeds 2000/2001 are the same as in the first note, 2005/2010 not chosen for effect):
`grid_vanilla_sad.png`, `grid_angry_kept_vs_simple.png` (Drive `results/`).

## Takeaway
1. **The text sad slider does not produce sad faces** (P(sad) ≤ 0.09, the face stays neutral in the grid) — the
   muscle-description prompt does not help. Instead it changes **skin tone / ethnicity, hair and clothes** (identity
   0.36 at 1.5, hair ΔE 23.5). → D9 fallback: image-based sad slider (KDEF neutral/sad pairs). Our AU term
   (AU1+4+15) is the other way to force the sad muscles.
2. **Angry without kept words**: stronger expression (62% at 1.5) and the age classifier shows less ageing, but the
   grid shows other side effects: shirts disappear, skin tone changes, open-mouth "screaming" faces. The age
   classifier is unreliable on such extreme faces (45M @1.5: −0.71) → the human study / second age model matter.
   Surprisingly the "kept words" version (age/gender in every prompt) ages faces **more** and turns photos B/W.
3. All vanilla sliders lose a lot of identity (cos 0.32–0.53 vs. 0.64 for the prompt) — the identity and
   outside-face terms of our loss target exactly this.
4. Skin tone / ethnicity change is a side effect the proposal did not list; worth one sentence in the report and
   possibly a skin-colour check in `evaluate.py` (mean Lab of the face region vs. reference).
