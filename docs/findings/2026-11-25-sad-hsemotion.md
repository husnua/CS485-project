# Does a second expression classifier recognize sadness?

On the frozen test portraits, HSEmotion labels 116 of 180 outputs from our slider as sad.
It also labels 118 of 180 KDEF slider outputs as sad. The largest difference between
classifiers is their assessment of the KDEF baseline.

| Condition | Primary ViT sad | HSEmotion sad | Faces detected |
|---|---:|---:|---:|
| Same-seed neutral reference | — | 4/180 (2.2%) | 164/180 |
| Sad prompt | 17/180 (9.4%) | 19/180 (10.6%) | 162/180 |
| KDEF image slider, scale 1.5 | 52/180 (28.9%) | 118/180 (65.6%) | 164/180 |
| Our slider A, scale 2.0 | 108/180 (60.0%) | 116/180 (64.4%) | 173/180 |

Both classifiers recognize sadness more often with either slider than with the prompt alone.
Only the primary classifier shows a recognition gain for our slider over KDEF at the published
scales. On HSEmotion the paired difference (ours minus KDEF) is −1.1 percentage points
(95% bootstrap interval −12.2 to +10.6 points, resampling 30 seeds with replacement and keeping
all six cells per seed, 10,000 draws, RNG seed 485). Human ratings remain pending.

## Recognition across the six prompt groups

Each entry counts portraits classified as sad out of 30. Ages and genders are those specified
in the generation prompt. Within each row, all methods use the same 30 seeds.

| Age | Gender | Prompt ViT / HSE | KDEF ViT / HSE | Our slider ViT / HSE |
|---:|---|---:|---:|---:|
| 25 | Man | 1 / 2 | 8 / 18 | 25 / 26 |
| 25 | Woman | 1 / 1 | 2 / 14 | 9 / 14 |
| 45 | Man | 4 / 3 | 11 / 24 | 23 / 27 |
| 45 | Woman | 3 / 2 | 16 / 22 | 19 / 17 |
| 65 | Man | 3 / 3 | 4 / 20 | 17 / 20 |
| 65 | Woman | 5 / 8 | 11 / 20 | 15 / 12 |

For our slider, both classifiers recognize sadness more frequently in portraits prompted as men
at each age. For the 25-year-old prompts, the detector found all 30 faces in both groups.
These counts describe the generated test sample. Whether raters perceive the same differences
remains open.

On 72 KDEF outputs HSEmotion predicted sadness while the primary ViT predicted another expression.
The ViT labeled 55 of these neutral, 7 angry, 5 happy, 3 fearful and 2 disgusted.
In the opposite direction, 6 KDEF outputs received a sad prediction only from the ViT.

## Reproduction

Local branch `utku/sad-evaluation`. The original test manifest contains seeds 1000–1029
and six age/gender cells. Both slider conditions are ungated. We used the same padded Haar face
crops as the primary evaluator. The detection flags agree on all 540 edited images. A missed face
counts as unrecognized in the denominator. Primary results were read from the original `paired.csv`.
The HSEmotion ONNX model `enet_b0_8_best_vgaf` ran with OpenCV DNN 4.12.0 on CPU.
See the [run instructions](../../README.md#independent-sadness-evaluation) and the
[original test directory](https://drive.google.com/drive/folders/1Bm_XYlZbIabsRrEi88prSd8Hq5CVJJVz).
