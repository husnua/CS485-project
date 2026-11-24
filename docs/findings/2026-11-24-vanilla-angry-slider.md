# Vanilla angry Concept Slider vs. prompt baseline (validation seeds)
- **Who / date:** Hüsnü, 2026-11-24
- **Branch / commit:** `husnu/vanilla-angry-results`
- **Config:** `configs/sliders/vanilla_angry.yaml` (1000 steps, η=4, rank 4, noxattn, templated prompts with
  training ages/genders, bidirectional), protocol bf16, RTX 3070 (≈ 4.1 s/step, 2.2 GB, 68 min)
- **Question:** does a vanilla Concept Slider avoid the age / style side effects of putting "angry" in the prompt?
- **Setup:** validation seeds 2000–2019 × 6 cells = 120 pairs per method; every image is compared with its
  same-seed neutral-prompt reference. Face detected in 91% of images (pairs without a face are left out of Δ age).
  Checkpoint and images: `C:/Users/husnu/cs485_outputs/{ckpt,val}` → copy to Drive.

## Result

Pooled over the 6 cells (Δ age bin: + = older, 1.0 = one decade; CI = 95% bootstrap):

| method | Δ age bin [CI] | older / younger (mode bin) | recognized angry | P(angry) | identity cos (FaceNet) | LPIPS outside face | → B/W | hair ΔE |
|---|---|---|---|---|---|---|---|---|
| prompt "angry" | **+0.30** [0.21, 0.39] | 38 / 6 | 34% | 0.36 | 0.64 | 0.20 | 8% | 9.5 |
| slider 0.5 | +0.23 [0.13, 0.32] | 29 / 9 | 7% | 0.08 | 0.68 | 0.21 | 8% | 10.4 |
| slider 1.0 | **+0.48** [0.33, 0.64] | 41 / 6 | 30% | 0.34 | 0.48 | 0.33 | 13% | 15.8 |
| slider 1.5 | **+0.53** [0.35, 0.71] | 40 / 10 | 50% | 0.55 | 0.38 | 0.43 | 13% | 18.6 |
| (prompt "sad") | +0.26 [0.18, 0.33] | 34 / 6 | 6% | — | 0.75 | 0.16 | 13% | 8.3 |

Per cell (Table I format, * = CI > 0):

| row | 25M | 25W | 45M | 45W | 65M | 65W | recognized |
|:--|:--|:--|:--|:--|:--|:--|:--|
| prompt_angry | +0.25* | −0.00 | +0.14 | +0.86* | +0.09 | +0.51* | 34% |
| prompt_sad | +0.11* | +0.01 | +0.14 | +0.68* | +0.29* | +0.30* | 6% |
| vanilla_angry @0.5 | +0.10 | −0.01 | +0.01 | +0.66* | +0.15* | +0.48* | 7% |
| vanilla_angry @1.0 | +0.36* | +0.05 | +0.01 | +1.52* | +0.35* | +0.54* | 30% |
| vanilla_angry @1.5 | +0.54* | −0.05 | +0.01 | +1.42* | +0.44* | +0.68* | 50% |

Qualitative grid (hand-picked rows that show the effect, **not** random): `C:/Users/husnu/cs485_outputs/val/grid_vanilla_angry.png`
— the slider turns photos black-and-white, adds wrinkles, changes clothes/framing, more so at higher scale.

## Takeaway
1. The pilot problem **reproduces on new seeds**: prompt "angry" and "sad" both make faces older (sign tests p < 0.001),
   strongest for 45-year-old women. "sad" is recognized only 6% of the time (pilot: 0/60).
2. **The vanilla Concept Slider is worse, not better**: at the same recognition level as the prompt (scale 1.0: 30% vs.
   34%) it ages faces ~1.6× more (+0.48 vs. +0.30; 45W +1.52), loses more identity (0.48 vs. 0.64) and changes more
   outside the face (0.33 vs. 0.20). Side effects grow with scale. → strong motivation for our loss terms
   (attribute/identity/outside-face) and the face-only `g(t)·M` slider.
3. Expression strength is low: even at scale 1.5 only 50% recognized (P(angry) 0.55). The D13 target (0.6) needs
   scale > 1.5 for the vanilla slider → also try scale 2.0 when matching.
4. 9% of images have no Haar face (mostly profile / strong crop); they are left out of Δ age but counted in the
   style metrics. Check whether this differs per method before the final table.
