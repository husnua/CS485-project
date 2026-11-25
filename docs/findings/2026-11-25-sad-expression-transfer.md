# Preserving the neutral identity during a sadness edit

We tested an inference-time correction on the existing 120 validation pairs, using frozen
`new_sad_A@2` renders and their same-seed neutral references. The correction moves the
neutral brow and mouth landmarks towards the expression in the slider render. It then
transfers luminance detail to the aligned regions, retaining the reference skin chroma,
head pose, hair, clothing and background outside the soft mask.

| Output | Primary ViT recognized sad (all 120) | FaceNet cosine (111 common pairs) | Skin colour change |
|---|---:|---:|---:|
| Neutral reference | 4/120 (3.3%) | 1.000 | 0.0 |
| Original slider | 76/120 (63.3%) | 0.239 | 35.4 |
| Local brow/eye and mouth regions | 35/120 (29.2%) | 0.685 | 1.5 |
| Inner face with broader shading | 59/120 (49.2%) | 0.382 | 4.9 |

Both versions improved identity and colour preservation at a cost in sadness recognition.
The inner-face version recovered 24 more sad predictions than the local version, but in the
first validation seed it also introduced visible shading and cheek seams on turned heads.
These are validation trade-offs. Neither variant matched the original slider's recognition.
Human ratings of naturalness remain pending.

Landmarks were available on 113/120 pairs. For the remaining seven, both versions returned
the original neutral image and those images remained in the recognition and skin-colour
denominators. The identity column uses the same 111 subjects with valid reference and output
embeddings across all three edits. Skin colour is the existing evaluator's mean-face LAB
distance. See the [reproduction commands](../../README.md#sadness-expression-transfer-experiment).

## Frozen test comparison

We applied both validation settings to 180 pairs (seeds 1000–1029, all six cells) without
changing the transfer function. Both use the same original slider at scale 2.0.

| Output | Primary ViT sad | Independent HSEmotion sad | FaceNet cosine | Skin colour change |
|---|---:|---:|---:|---:|
| Neutral reference | 4/180 (2.2%) | 4/180 (2.2%) | 1.000 | 0.0 |
| Original slider | 108/180 (60.0%) | 116/180 (64.4%) | 0.246 | 32.4 |
| Local brow/eye and mouth regions | 34/180 (18.9%) | 83/180 (46.1%) | 0.717 | 1.3 |
| Inner face with broader shading | 78/180 (43.3%) | 91/180 (50.6%) | 0.415 | 4.6 |

Identity uses the same 154 pairs with valid embeddings across all edits. Colour and both
recognition rates include all 180 outputs. On 20 pairs landmarks were unavailable and the
output equalled the neutral portrait. Baseline sadness decisions from both classifiers
matched the archived predictions on every original slider image. The inner-face transfer
preserved more identity and colour than the original slider, but both classifiers recognized
sadness less often. Broad shading still produced visible artifacts on some cheeks and around
the eyes in the first test seed.

## Did the same image retain sadness and gain identity similarity?

For the inner-face variant, 83 of the 154 comparable original slider images received a sad label
from both expression classifiers. Of those 83, 55 retained both sad labels after transfer, and
50 of the 55 also increased FaceNet similarity to the corresponding neutral reference. This is
a within-portrait comparison. A positive change in cosine alone cannot verify identity.

For the local variant, 23 comparable images kept both sad labels and gained identity similarity.
One illustrative example is the 65-year-old woman at seed 1022, the median corrected cosine
among those 23 examples. Her similarity rose from 0.211 to 0.752. Her hair, lighting and
clothing follow the reference, and her brow shading still looks exaggerated.
