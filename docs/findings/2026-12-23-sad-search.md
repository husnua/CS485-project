# Sad: "weeping, sorrowful" text slider is recognized in 55% on the test set and keeps the person

**Decision:** our sad method is now a text slider with the wording "weeping, sorrowful" and the same loss, gate and mask as for anger
(`configs/sliders/new_sad_text_g.yaml`, scale 2.25). It replaces the ungated KDEF-based slider `new_sad_A`.

## Test result (seeds 1000–1029, 180 pairs per row)

| Method | sad (ViT / HSEmotion) | identity | Δage ViT [95% CI] | Δage FairFace [95% CI] | LPIPS outside | skin ΔE |
|---|---:|---:|---:|---:|---:|---:|
| prompt "sad" | 9% / 11% | 0.71 | +0.21 [0.14, 0.29] | +0.17 [0.10, 0.24] | 0.18 | 7.7 |
| KDEF image slider @ 1.5 | 29% / 66% | 0.27 | +0.14 [−0.01, 0.27] | −0.05 [−0.16, 0.05] | 0.48 | 27.7 |
| old method `new_sad_A` @ 2 | 60% / 64% | 0.24 | −0.15 [−0.34, 0.03] | −0.26 [−0.39, −0.13] | 0.53 | 32.4 |
| **new method `text_p1` @ 2.25** | **53% / 57%** | **0.64** | +0.17 [0.07, 0.26] | +0.09 [0.01, 0.16] | **0.09** | **4.3** |

Mean recognition: new 55% [49, 61], old 62% [54, 71], prompt 10% [6, 15] (bootstrap over seeds). Only this one new slider was run on
the test seeds, with a rule fixed before round 2.

![neutral, prompt, KDEF slider, old slider, new slider](sad-search/test/test_grid.jpg)

Rows: test seeds 1000 and 1001, all six age/gender cells (not hand-picked).

**What is still wrong**

- **Aging is not removed:** the shift is small but significant with both age models, and not clearly smaller than the prompt's.
- **Read as angry:** 12% (ViT) / 30% (HSEmotion) of the test images. The slider mostly lowers the brow (AU4 +1.88); the mouth corners
  (AU15 +0.09) and inner brows (AU1 +0.08) barely move.
- **Eyes are often closed or lowered.**
- **Young men are weakest:** 43% (ViT) but only 7% (HSEmotion).
- **Hands:** in 14 of 180 test images a hand touches or covers part of the face (one visual pass over contact sheets, approximate). Without them recognition is the same (53% / 56%), so hands do not explain the result.
- **One training seed per slider.**

## What does our loss add? (control, test seeds, 180 pairs)

`c_plain` is a plain Concept Slider with the same wording, gate, mask and training settings, but without our loss. Its test scales were
fixed in advance: 2.25 (same scale) and 1.5 (the validation scale with the closest `sad`). Both sliders were drawn on the same A100.

| Slider @ scale | sad | identity | Δage ViT [95% CI] | Δage FairFace [95% CI] | skin ΔE |
|---|---:|---:|---:|---:|---:|
| **ours @ 2.25** | 55.6% | 0.63 | **+0.16 [0.05, 0.26]** | **+0.06 [−0.01, 0.13]** | 4.5 |
| without our loss @ 1.5 (matched sadness) | 57.2% | 0.64 | +0.49 [0.40, 0.59] | +0.28 [0.21, 0.35] | 5.2 |
| without our loss @ 2.25 (same scale) | 67.2% | 0.48 | +0.51 [0.37, 0.66] | +0.21 [0.11, 0.31] | 7.5 |

Paired difference at matched sadness (ours minus control, bootstrap over seeds): Δage −0.33 [−0.44, −0.25] (ViT) and −0.21 [−0.28, −0.16]
(FairFace); sad −1.7 points [−7.2, 3.9]; identity +0.00 [−0.02, 0.02].

- **The wording makes the face sad; our loss removes about two thirds of the aging** (ViT: +0.49 → +0.16) at the same sadness and
  identity. This is the same pattern as for anger (+0.34 → +0.12).
- The loss makes the slider weaker per unit of scale: it needs 2.25 instead of 1.5.
- The gain in identity over the old slider comes from the text slider with gate and mask, not from the loss.
- The chosen slider drawn again on the A100 gives nearly the same numbers as the first test run on an L4 (55.6% vs. 55.0%, Δage +0.16
  vs. +0.17, identity 0.63 vs. 0.64).

## Question

Our sad sliders either change the person or show little sadness. Can another wording, other training pairs, an earlier gate or
another scale give a sad face **and** keep identity, age and skin colour?

| Suspected cause | What we try | Stage |
|---|---|---|
| The word "sad" barely changes SD1.5's faces | 12 wordings, prompt only | `screen` |
| The gate that protects identity removes the expression | existing sliders with gate 0/2/3/5 and the face mask | `inference` |
| 6 KDEF pairs bring their photo look | 24 KDEF people, loss only inside the face | `train --family kdef` |
| Any foreign photo look is copied | neutral/sad pairs made by SD1.5 itself | `pairs`, `train --family synth` |
| The text slider had nothing to amplify | text slider with the best two wordings | `train --family text` |
| Round 1 winner looks angry, eyes closed | negative "angry, frowning"; "open eyes" wording; AU loss without the brow lowerer (AU4) | round 2: `inference2`, `train --only t2_*` |

## How it works

1. `screen` picks the two wordings that are most often recognized as sad: "weeping, sorrowful" and "devastated, sobbing".
2. Every candidate slider makes the same portraits: 3 ages × 2 genders × seeds 2000–2009 = 60 images per scale.
3. `report` measures them. `sad` = mean recognition of two expression models (ViT, HSEmotion). A row is `ok` only if
   identity ≥ 0.50, |Δage| ≤ 0.30 bins (ViT and FairFace), skin ΔE ≤ 12 and at most 10% of images have no detected face.
4. `confirm` repeats the best three on seeds 2010–2019, which were not used for the choice.
5. `final` takes the `ok` row with the highest `sad` on all 20 validation seeds and measures only that one on the test seeds
   1000–1029, once. This rule was fixed before round 2.

The networks in the training loss (LibreFace AU, ArcFace, attribute net) are not the ones used for measuring.

Slider names: `text_p1` / `text_p2` = text slider with wording 1 / 2; `_s3` = trained with the gate at step 3 (otherwise 5);
`_i3` / `_i4` = same weights, gate at step 3 / 4 only at inference; `_au` = 3× AU loss, only AU1 + AU15; `_sc` = random training scale;
`old_*` = earlier sliders with new inference settings; `t2_*` = round 2. All settings: `configs/sad_search/search.yaml`.

## Result of round 1 (seeds 2010–2019, n = 60 per row)

| Slider @ scale | sad | identity | Δage ViT / FairFace | skin ΔE | ok |
|---|---:|---:|---:|---:|---|
| prompt "sad" | 3.3% | 0.757 | +0.38 / +0.19 | 7.6 | no (age) |
| **`text_p1` @ 2** | **36.7%** | **0.694** | +0.20 / +0.04 | 4.1 | **yes** |
| `text_p2` @ 2 | 33.3% | 0.702 | +0.25 / +0.12 | 4.1 | yes |
| `old_kdef_s3M` @ 1.5 | 33.3% | 0.500 | +0.40 / +0.28 | 9.8 | no (age) |
| `old_A_s0` @ 2 (earlier method A, no gate) | 69.2% | 0.199 | +0.37 / +0.09 | 36.0 | no |

- Ideas that did not work: the 24-person KDEF sliders and the SD1.5-pair sliders stay at or below 10% `sad` within the limits.
- Open problems of `text_p1`: often read as angry, eyes often closed, weak on young men, and the mouth corners (AU15) barely move.

![columns: neutral, prompt sad, text_p1 @2, text_p2 @2, old_kdef_s3M @1.5, old_A_s0 @2](sad-search/round1/confirm_grid.jpg)

Columns: neutral, prompt "sad", `text_p1` @ 2, `text_p2` @ 2, `old_kdef_s3M` @ 1.5, `old_A_s0` @ 2. Rows: seeds 2010 and 2011, six
age/gender cells each (not hand-picked).

## Round 2

| Slider @ scale (search seeds 2000–2009, n = 60) | sad | read as angry | identity | ok |
|---|---:|---:|---:|---|
| `text_p1` @ 2.25 | 54.2% | 19.2% | 0.544 | yes |
| `t2_open` @ 2 ("teary open eyes" wording) | 40.8% | 18.3% | 0.567 | yes |
| `t2_no4` @ 2 (AU loss without AU4) | 34.2% | 15.0% | 0.647 | yes |
| `t2_anti` @ 2.5 (negative "angry, frowning") | 25.8% | 2.5% | 0.659 | yes |
| `t2_anti_no4` @ 2.5 | 15.0% | 0.8% | 0.650 | yes |
| `t2_open_anti` @ 2.5 | 5.8% | 6.7% | 0.724 | yes |

None of the five new sliders beats the round 1 slider at a slightly higher scale. Pushing away from "angry" does remove the angry look,
but most of the sadness goes with it.

| Finalists, all 20 validation seeds (n = 120) | sad | identity | ok |
|---|---:|---:|---|
| **`text_p1` @ 2.25 (winner)** | **49.2%** | 0.586 | yes |
| `text_p2` @ 2.25 | 44.6% | 0.560 | yes |
| `text_p1_i4` @ 1.75 | 41.7% | 0.619 | yes |
| `text_p1` @ 2 | 40.0% | 0.660 | yes |
| `old_kdef_s3M` @ 1.5 | 30.4% | 0.503 | yes |
| `old_A_s0` @ 2 (old method) | 66.7% | 0.229 | no |

## Data in this repository ([sad-search/](sad-search/))

| File | Content |
|---|---|
| `round1/` | tables (`report.md`, `confirm.md`), chosen wordings and sliders, example grid |
| `round2/` | the same tables for round 2, `finalists.md` and the winner (`final.json`) |
| `control/` | the slider without our loss: validation and test tables, per-image test measurements |
| `test/` | test table, pooled rows with confidence intervals, per-image measurements of the new slider, labelled grid |
| `pooled.csv` | one row per slider and scale, over all validation images, with confidence intervals |
| `per_image.csv.gz` | every measurement for each of the 4,980 validation images |
| `metadata.csv.gz` | prompt, seed, age, gender, slider and scale of each image; joins on `path` |
| `pairs/` | the SD1.5 neutral/sad pairs: candidates with filter scores, the chosen pairs, preview |
| `train_logs/` | loss values during training, one JSON object per line |

`pandas.read_csv` opens the `.csv.gz` files directly. The images and slider weights are too large for git; they are in Drive under
`cs485_project/sad_search/{images,checkpoints}`. KDEF photos must not be redistributed and are not in this repository.

## How to run

**On Colab** (L4 or A100; a T4 has no bf16): copy the code with `tools/sync_code_to_drive.sh` (set `SRC` and `DST` for your computer), copy
`tools/colab_jobs/*.sh` to Drive `cs485_project/colab_queue/`, then run `notebooks/colab_queue_runner.ipynb`. It runs the jobs in
order. After a disconnect, run the cell again: finished images and sliders are skipped.

| Jobs | Content |
|---|---|
| 23–28 | round 1: screen, inference, pairs + synth, kdef, text, confirm |
| 29–32 | round 2: inference2, train, confirm, final (test) |
| 33 | control: the chosen wording without our loss, validation and test |

**One stage by hand** (`P` = the `cs485_project` folder, from the repository root):

```bash
export PYTHONPATH=src CS485_PORTRAITS=$P/train_portraits CS485_ATTR_CKPT=$P/checkpoints/attr_resnet18.pt
python -m emoslider.sad_search screen --out $P/sad_search --ckpt $P/checkpoints
python -m emoslider.sad_search train --family text --only text_p1 --out $P/sad_search --ckpt $P/checkpoints
python -m emoslider.sad_search report --out $P/sad_search --ckpt $P/checkpoints
```

The `kdef` family also needs `CS485_KDEF` (your own licensed KDEF folder). Do not run `final` or `control` by hand: they use the test seeds.

**The final slider without the search:**

```bash
python -m emoslider.train_slider --config configs/sliders/new_sad_text_g.yaml --out CKPT
python -m emoslider.generate --out OUT --split validation --method slider --lora CKPT/new_sad_text_g.safetensors \
    --name new_sad_text_g --target sad --scales 2.25 --slider-start 5 --face-mask
```

The existing weights are Drive `sad_search/checkpoints/text_p1.safetensors`
(SHA-256 `4607123cec5d857cd7ba4f72f8adb2bb0fa02271166815745d1a57ddb7876950`).

## Takeaway

Text sliders can express sadness. Our first one failed most likely because SD1.5 hardly draws the word "sad" (it also had no gate, mask
or extra loss, so this is not proven). With a wording SD1.5 can draw, the method we use for anger also works for sadness: slightly lower recognition than the old slider, but it is still the same
person with natural skin colour. The wording gives the sadness, and our loss removes about two thirds of the aging that comes with it.
