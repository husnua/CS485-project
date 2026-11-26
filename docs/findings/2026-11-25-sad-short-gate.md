# Earlier or later sadness edits on the same portraits

We varied only the inference start step of the existing `new_sad_A` slider at scale 2.0.
This small validation experiment used the first two validation seeds (2000 and 2001)
and all six age/gender cells. We regenerated all four conditions locally on an RTX 3050
with SD1.5, bf16, batch size one, the project's 25-step protocol and CFG 7.5. The slider
had no face mask, post-processing or additional training.

| Start | ViT recognized sad | Mean P(sad) | Mean FaceNet similarity |
|---|---:|---:|---:|
| Neutral reference | 0/12 | 0.003 | 1.000 |
| Immediate | 8/12 | 0.592 | 0.351 |
| After 2 steps | 6/12 | 0.442 | 0.454 |
| After 3 steps | 3/12 | 0.178 | 0.563 |

Faces were detected in all conditions for all 12 subjects. Four subjects retained their
original sad label and gained neutral-reference similarity with the two-step delay; two did
so with the three-step delay. Both delays increased mean identity similarity while reducing
recognition. The subset covers only two seeds and cannot establish performance on the full
validation set. For reproduction, use the project's `generate --method slider` entry point
with `--split validation --limit-seeds 2 --batch-size 1 --target sad --scales 2.0` and
distinct names for `--slider-start 0`, `2` and `3`. The checkpoint SHA-256 is
`c32f1b7b79f37f120db1e6536618900e5f2f99c5474240e4fba33a37e27fd314`.
