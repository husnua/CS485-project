# Sad search: new wordings, pairs, gates and scales (validation; round 2 still running)

**Status, 2026-12-23 14:20 (UTC+3):** round 1 is finished. Round 2 is running on Colab: its no-training part is done, the
first of its five new sliders (`t2_anti`) is trained and the second (`t2_open`) is in training. None of the new sliders has a
test-set number yet, and the sad method in the report is unchanged until round 2 is done.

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

## Round 2 so far (search seeds 2000–2009 only, not confirmed)

| Slider @ scale | sad | read as angry | identity | no face | ok |
|---|---:|---:|---:|---:|---|
| `text_p1` @ 2 (round 1) | 43.3% | 26.7% | 0.624 | 10.0% | yes |
| `text_p1` @ 2.25 | 54.2% | 19.2% | 0.544 | 10.0% | yes, at the no-face limit |
| `text_p1_i4` @ 1.75 | 49.2% | 21.7% | 0.565 | 6.7% | yes |
| `text_p2` @ 2.25 | 49.2% | 21.7% | 0.520 | 8.3% | yes |
| `text_p2` @ 2.5 | 63.3% | 17.5% | 0.454 | 5.0% | no (identity) |

These rows were used for choosing, so expect lower numbers on new seeds: `text_p1` @ 2 fell from 43.3% to 36.7%.

## Data in this repository ([sad-search/](sad-search/))

| File | Content |
|---|---|
| `round1/` | tables (`report.md`, `confirm.md`), chosen wordings and sliders, example grid |
| `round2_partial/` | table and current top three after the no-training part of round 2 |
| `pooled.csv` | one row per slider and scale, over all images made so far, with confidence intervals |
| `per_image.csv.gz` | every measurement for each of the 3,900 images |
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

**One stage by hand** (`P` = the `cs485_project` folder, from the repository root):

```bash
export PYTHONPATH=src CS485_PORTRAITS=$P/train_portraits CS485_ATTR_CKPT=$P/checkpoints/attr_resnet18.pt
python -m emoslider.sad_search screen --out $P/sad_search --ckpt $P/checkpoints
python -m emoslider.sad_search train --family text --only text_p1 --out $P/sad_search --ckpt $P/checkpoints
python -m emoslider.sad_search report --out $P/sad_search --ckpt $P/checkpoints
```

The `kdef` family also needs `CS485_KDEF` (your own licensed KDEF folder). Do not run `final` by hand: it uses the test seeds.

## Takeaway

A wording that SD1.5 can draw gives the first sad slider within our limits, at about 37% recognition on unseen validation seeds against
3% for the prompt. It is not solved: the strong old slider is recognized more often, but only by changing the person. Next: finish
round 2, test the one winner, then update the method and the report.
