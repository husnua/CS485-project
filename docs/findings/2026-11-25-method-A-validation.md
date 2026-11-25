# Our loss (method A, no attribute term): helps sad, does not help angry — global changes come from early steps
- **Who / date:** Hüsnü (overnight Colab run, L4), 2026-11-25
- **Configs:** `configs/sliders/new_angry_A.yaml`, `configs/sliders/new_sad_A.yaml` (terms au, identity,
  lpips_outside, face_color with the gradient-probe λ; 1000 steps). Eval: Colab queue job `04_eval_val_A.sh`,
  all methods in one folder `val_colab/` (same references), 20 validation seeds × 6 subjects = 120 pairs per row.
- **Grids:** `grid_val_sad_A.png`, `grid_val_angry_A.png` (Drive `results/`, seeds 2003 and 2011).
  Made with `python tools/make_grid.py`.

## Sad: ours (text slider + loss) vs. KDEF image slider

| method | Δ age bin [CI] | recognized sad | P(sad) | identity cos | LPIPS outside | skin ΔE | ΔAU1 | ΔAU4 | ΔAU17 |
|---|---|---|---|---|---|---|---|---|---|
| prompt "sad" | +0.26 [0.17, 0.36] | 8% | 0.07 | 0.74 | 0.19 | 7.8 | −0.00 | 0.45 | −0.01 |
| KDEF image slider @1.5 | +0.05 [−0.17, 0.27] | 41% | 0.38 | 0.24 | 0.52 | 29.0 | 0.48 | 1.49 | 0.17 |
| KDEF image slider @2.0 | −0.89 [−1.17, −0.61] (broken) | 50% | 0.55 | 0.05 | 0.66 | 50.9 | 0.09 | 1.38 | 0.43 |
| **ours A @1.5** | +0.17 [0.01, 0.32] | 4% | 0.06 | 0.49 | 0.41 | 14.9 | 0.15 | 1.68 | 0.05 |
| **ours A @2.0** | **+0.00 [−0.23, 0.23]** | **63%** | 0.61 | 0.24 | 0.57 | 35.4 | 0.56 | 2.33 | 0.13 |

(AUs are LibreFace — also in our loss, so "also used in training". Numbers for the KDEF slider differ slightly
from the local run in the previous note: different GPU, same seeds.)

**Takeaway:** the text sad slider alone never got above 8%; with our AU + preservation terms it reaches **63%
recognized sad at scale 2 with no age shift**, versus 41% for the KDEF slider at the same identity (0.24) and
50% for the KDEF slider at 2.0, which breaks the images. The expression only appears above scale ~1.7 (4% at
1.5), so the slider is "late". Remaining problems at 2.0: reddish skin (ΔE 35), some race / hair changes
(grid rows 1 and 4).

## Angry: ours ≈ vanilla text slider

| method | Δ age bin [CI] | recognized angry | identity cos | LPIPS outside | skin ΔE | B/W switch | ΔAU4 |
|---|---|---|---|---|---|---|---|
| vanilla @1.0 | +0.33 [0.13, 0.50] | 28% | 0.51 | 0.36 | 14.4 | 20% | 1.36 |
| vanilla @1.5 | +0.47 [0.27, 0.67] | 52% | 0.35 | 0.46 | 19.9 | 22% | 1.91 |
| ours A @1.0 | +0.34 [0.20, 0.49] | 21% | 0.49 | 0.39 | 15.0 | 27% | 1.60 |
| ours A @1.5 | +0.45 [0.29, 0.62] | 40% | 0.38 | 0.47 | 20.2 | 27% | 2.06 |

**Takeaway:** no gain. In the grid both sliders make the same global changes (dark vignette, bare shoulders, new
hair style, B/W). Our terms compare x̂₀ with and without the slider only at **late t (100–400)**, starting from the
same x_t — but these changes are made at **early** steps, before x_t is shared, so the loss never sees them.
For sad the slider is weaker and the KDEF-free text slider had no strong global prior, so the late-t terms are
enough. Consequences:
1. the stronger AU λ run (`*_A_au3`, running) will not fix angry by itself;
2. this is direct evidence for Stage 5: a **time gate g(t)** that switches the slider off at early t (and the face
   mask M) should remove exactly these global changes — next thing to implement (issue #6);
3. alternatively sample x_t for the x̂ terms by running the slider-on chain from noise (costly).

## Update: AU weight ×3 (`*_A_au3`, Colab jobs 05/06)

| method | Δ age bin [CI] | recognized | identity cos | LPIPS outside | skin ΔE | ΔAU1 | ΔAU4 | ΔAU15 |
|---|---|---|---|---|---|---|---|---|
| sad A @1.5 / @2.0 | +0.17 / +0.00 | 4% / 63% | 0.49 / 0.24 | 0.41 / 0.57 | 14.9 / 35.4 | 0.15 / 0.57 | 1.68 / 2.33 | 0.02 / 0.15 |
| **sad A_au3 @1.5 / @2.0** | +0.46 / +0.23 | **32% / 73%** | 0.44 / 0.23 | 0.41 / 0.57 | 14.6 / 36.0 | 0.32 / 1.18 | 2.99 / 3.17 | 0.07 / 0.42 |
| angry A @1.0 / @1.5 | +0.34 / +0.45 | 21% / 40% | 0.49 / 0.38 | 0.39 / 0.47 | 15.0 / 20.2 | | 1.60 / 2.06 | |
| angry A_au3 @1.0 / @1.5 | +0.33 / +0.50 | 27% / 35% | 0.47 / 0.30 | 0.38 / 0.47 | 14.4 / 17.7 | | 1.96 / 1.64 | |

**Takeaway:** for sad, 3× AU makes the slider express earlier and stronger (73% at 2.0, the sad AUs 1/4/15 all
rise) at the same identity / outside-face cost — but faces age more (+0.46 at 1.5): the AU network partly reads
wrinkles as "sad". For angry, still no gain (global early-step changes dominate, see the gate note). Keep λ_AU = 3e-4
for the main run and use the attribute term + gate against aging; au3 goes to the ablation table.

## Update: full method (A + CelebA attribute term, λ_attr 0.023; Colab jobs 07/08)

| method | Δ age bin [CI] | recognized | identity cos | LPIPS outside | skin ΔE |
|---|---|---|---|---|---|
| vanilla angry @1.0 / @1.5 | +0.33 / +0.47 | 28% / 52% | 0.51 / 0.35 | 0.36 / 0.46 | 14.4 / 19.9 |
| angry A @1.0 / @1.5 | +0.34 / +0.45 | 21% / 40% | 0.49 / 0.38 | 0.39 / 0.47 | 15.0 / 20.2 |
| **angry full @1.0 / @1.5** | +0.24 / +0.34 | 17% / 33% | 0.54 / 0.38 | 0.38 / 0.47 | 14.5 / 19.1 |
| sad A @1.5 / @2.0 | +0.17 / +0.00 | 4% / 63% | 0.49 / 0.24 | 0.41 / 0.57 | 14.9 / 35.4 |
| **sad full @1.5 / @2.0** | +0.16 / +0.10 | 3% / 40% | 0.55 / 0.30 | 0.38 / 0.54 | 13.2 / 30.8 |

**Takeaway:** the attribute term lowers the age shift of the angry slider (+0.34 vs. +0.47 at 1.5) but it also
weakens the expression (33% vs. 52%); at matched recognition (full @1.5 33% vs. vanilla @1.0 28%) the age shift is
the same (+0.34 vs. +0.33). So without the gate the new loss mostly trades strength for less aging. Sad: the
attribute term also makes the slider weaker (40% vs. 63% at 2.0). Next: the gated full method (jobs 10/11), where
the global changes are removed by g(t)·M and the loss only has to handle the face itself; compare at matched
recognition with "vanilla + g(t)·M" (docs/findings/2026-11-25-face-mask-and-gate.md).
