# KDEF image sad slider works but imports KDEF look; loss terms ready, λ from gradient probe
- **Who / date:** Hüsnü (overnight run), 2026-11-25
- **Configs:** `configs/sliders/image_sad.yaml` (6 KDEF pairs F03 F13 F31 M11 M14 M32, straight, 1000 steps,
  RTX 3070 9 min), `configs/sliders/new_*_A.yaml`, `src/emoslider/probe_grads.py`

## 1. Image-based sad slider (KDEF) — validation seeds, 120 pairs per row

| method | Δ age bin [CI] | recognized sad | P(sad) | identity cos | LPIPS outside | skin ΔE | ΔAU1 | ΔAU4 | ΔAU15 | ΔAU17 |
|---|---|---|---|---|---|---|---|---|---|---|
| prompt "sad" | +0.26 [0.18, 0.34] | 6% | 0.07 | 0.75 | 0.16 | 7.6 | 0.00 | 0.33 | 0.01 | −0.01 |
| text sad slider @1.5 | −0.22 [−0.39, −0.07] | 8% | 0.09 | 0.36 | 0.50 | 17.6 | 0.05 | −0.18 | 0.00 | 0.01 |
| **KDEF sad slider @1.0** | +0.26 [0.15, 0.37] | 8% | 0.06 | 0.52 | 0.34 | 11.9 | 0.05 | 0.36 | 0.08 | 0.07 |
| **KDEF sad slider @1.5** | +0.15 [−0.02, 0.31] | **41%** | 0.37 | 0.29 | 0.49 | 28.5 | 0.42 | 1.55 | 0.12 | 0.27 |
| **KDEF sad slider @2.0** | −0.96 (broken images) | 54% | 0.56 | 0.08 | 0.64 | 50.4 | 0.25 | 1.26 | 0.18 | 0.41 |

(AU = LibreFace intensity 0–5; LibreFace is also in our loss, so AU numbers are "also used in training".)
Grid: `grid_image_sad.png` (Drive `results/`).

**Takeaway:** the first slider that really makes faces sad (41% at 1.5 vs. 6–8% before; AU1/AU4/AU17 up), but it
copies the **look of the KDEF photos**: reddish/pale skin, lighter skin tone (65W turns white), identity drops to
0.29; at 2.0 the images break. Text sliders cannot express sadness, image sliders carry dataset bias → exactly
the gap our identity / attribute / outside-face terms target. Because skin tone shifts so strongly we added a small
**face-colour** preservation term (mean colour inside the face mask, on vs. off) — not in the proposal.

## 2. Loss terms (all implemented, `src/emoslider/losses.py`)

| term | network (training only) | test metric uses instead |
|---|---|---|
| `au` | LibreFace combined ResNet-18 (AU intensities), hinge at τ, only s > 0 | (reported as "also in training") |
| `identity` | ArcFace IR101, WebFace4M (CVLface weights) | FaceNet VGGFace2 |
| `attributes` | CelebA ResNet-18 (Young, Male, Gray_Hair, Receding_Hairline, No_Beard) — training on Colab | ViT age, (MiVOLO) |
| `lpips_outside` | LPIPS-VGG outside the face mask | LPIPS-Alex outside the mask |
| `face_color` | mean face colour (new) | skin ΔE |

CPU sanity checks: ArcFace cos to reference — same image 1.00, angry prompt 0.58, vanilla slider 1.5 0.42, other
seed 0.21, other person 0.05. LibreFace on KDEF: sad raises AU4/15/17 (1.96 / 1.36 / 1.08 vs. ≤ 0.14 neutral),
angry raises AU4 (2.13).

## 3. Gradient probe → λ (vanilla angry slider loaded, 6 draws, late t 100–400)

| term | mean value | mean ‖∇‖ on LoRA | λ for ‖λ∇‖ ≈ ‖∇L_CS‖ |
|---|---|---|---|
| L_CS | — | 4.6e-4 | — |
| au (τ = 2) | 5.4 | 1.5 | 3e-4 |
| identity | 0.027 | 0.081 | 6e-3 |
| lpips_outside | 0.0037 | 0.0071 | 0.065 |
| face_color | ~0 | 1.3e-4 | 3.5 |

Runs `new_angry_A` / `new_sad_A` use these λ (no attribute term until the CelebA classifier exists); the D14
grid then scales them ×{0.3, 1, 3} on validation seeds.
