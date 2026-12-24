# Roadmap — Angry, Not Older

## Status · 24 December 2026

The experiments and human study are complete. The [IEEE report](docs/report/CS485-Angry-Not-Older_draftv4.pdf) builds locally in eight pages, including references.
The [LaTeX source](docs/report/latex/main.tex) supersedes the earlier Markdown draft.

## Remaining delivery checks

- [ ] Compile the latest source in Overleaf and check the figures, citations and page count.
- [ ] Have the team proofread the PDF, especially Section III-D and the training gate comparison.
- [ ] Confirm the form is closed and the submitted study uses the archived responses.
- [ ] Verify instructor access to the repository and submit the report and code.
- [ ] Confirm final presentation and demo arrangements.

The progress presentation is complete. A learned gate, more training seeds and a gate-matched anger retraining run are possible follow-ups.

## Work streams (5 people)

| Stream | Scope | Issues |
|---|---|---|
| A. Eval & baselines | test set generation, all metrics, training-free baselines, results tables | [#2](https://github.com/husnua/CS485-project/issues/2) |
| B. Sliders core | port Concept Sliders to our codebase, text & image sliders, training loop | [#7](https://github.com/husnua/CS485-project/issues/7) |
| C. Expression losses | LibreFace AU term (differentiable), ArcFace identity term | [#3](https://github.com/husnua/CS485-project/issues/3), [#4](https://github.com/husnua/CS485-project/issues/4) |
| D. Preservation losses | CelebA attribute classifier `s`, face-parsing mask, LPIPS-outside-face | [#5](https://github.com/husnua/CS485-project/issues/5) |
| E. Architecture | `g(t)·M` gated LoRA, masked-mixing baseline, inference-time mask | [#6](https://github.com/husnua/CS485-project/issues/6) |
| All | human rater study, findings log, report | [#8](https://github.com/husnua/CS485-project/issues/8), [#9](https://github.com/husnua/CS485-project/issues/9) |

---

## Stage 0 — Setup ✅

- [x] Everyone has push access to the repo; branch/PR rules agreed (README)
- [x] Shared storage: Drive folder with `checkpoints/` and `results/` — D3
- [x] Colab Pro accounts / budget sorted — D4
- [x] Shared code in `src/` and [Colab runner](notebooks/colab_queue_runner.ipynb)
- [x] KDEF terms accepted; data only local + private Drive (no redistribution) — D9
- [x] Freeze the **test protocol**: 30 new test seeds, 6 cells (25/45/65 × W/M), 4 expressions, 25 steps, CFG 7.5,
      512 px. Write seeds to `configs/test_protocol.yaml` and never train on them — D12 ✅

## Stage 1 — Evaluation pipeline + training-free baselines · Stream A · [#2](https://github.com/husnua/CS485-project/issues/2)

One script: `images/ → results table`, so every method is judged the same way.

- [x] Generation script (prompt × seed × method × slider scale) with fixed configs — `generate.py`
- [x] Metrics
  - [x] Age measured with ViT and FairFace ViT
  - [x] Expression measured with ViT and HSEmotion ([second-model results](docs/findings/2026-11-26-second-models-happy-maskedmix.md))

  - [x] AUs: AU1, AU4, AU5, AU15, AU17 intensities (LibreFace) — also used in training
  - [x] Identity vs. same-seed neutral (face-recognition model **different** from the training ArcFace): FaceNet (VGGFace2) — D7
  - [x] Outside-face change: LPIPS outside the face-parsing mask
  - [x] Style switch: grayscale detector, framing/crop change, hair-colour change
  - [x] Statistics: per-cell mean Δ, 95% bootstrap CI, sign test (reuse pilot code) — `evaluate.py`
- [x] Test prompt baselines and masked prompt switching on the frozen test seeds.
- [x] Choose scales on validation portraits and report recognition rates on the test split.

## Stage 2 — Vanilla Concept Sliders (baseline) · Stream B · [#7](https://github.com/husnua/CS485-project/issues/7)

- [x] Own trainer in `src/` (no fork, D5): `train_slider.py` + `lora.py`; official repo only as reference for L_CS
- [x] Angry slider (text): trained + evaluated on validation seeds — ages faces more than the prompt (docs/findings/2026-11-24-vanilla-angry-slider.md)
- [x] Sad slider (text) with muscle-description prompt — **fails** (2–8% recognized, changes skin tone/clothes): docs/findings/2026-11-25-vanilla-sad-and-simple-sliders.md
- [x] Trained a KDEF slider on six neutral/sad pairs. It changed identity and skin color.
- [x] Compared [CREMA-D](docs/findings/2026-11-26-crema-sad-validation.md), [expression transfer](docs/findings/2026-11-25-sad-expression-transfer.md) and [alternative wording](docs/findings/2026-12-23-sad-search.md). Selected “weeping, sorrowful”.

- [x] Concept Sliders with and without “preserve” words (baseline) — without kept words ages less but removes clothes / changes skin tone
- [x] Generated 400 neutral portraits outside the test ages and seeds. The auxiliary loss used the 370 with a detected face.

## Stage 3 — Loss terms · Streams C, D · [#3](https://github.com/husnua/CS485-project/issues/3) [#4](https://github.com/husnua/CS485-project/issues/4) [#5](https://github.com/husnua/CS485-project/issues/5)

Pipeline for every term: noisy neutral latent at late step t → one UNet pass → x̂₀ (DDPM formula) → VAE decode →
(differentiable) face crop/align → network. Do it once with slider on (x̂_on) and off (x̂_off).

- [x] x̂₀ prediction + VAE decode with gradients (`xhat.py`); terms plug into `losses.py`
- [x] Differentiable face crop: fixed box from the neutral image (`xhat.crop_faces`) — D8
- [x] **C:** LibreFace AU model in PyTorch (`au.py`), sensible on KDEF; AU term in `losses.py` — D8
- [x] **C:** ArcFace IR101 identity cosine term (`arcface.py`)
- [x] **D:** Trained the CelebA attribute classifier (`train_attr.py`).
- [x] **D:** LPIPS-VGG outside the face mask and a face-color term.

## Stage 4 — New loss: retrain the sliders · Streams B + C + D

- [x] Set loss weights using gradient probes and validation runs. We did not run the full proposed grid.
- [x] Trained [anger](configs/sliders/new_angry_g.yaml) and [sadness](configs/sliders/new_sad_text_g.yaml) with the five auxiliary terms.
- [x] Documented the training difference in the report. Only our anger slider used the gate during training. Both sadness sliders used it.

## Stage 5 — Face-only slider g(t)·M · Stream E · [#6](https://github.com/husnua/CS485-project/issues/6)

- [x] Multiply each LoRA output by `g(t)·M` (M resized to each UNet resolution)
- [x] Fixed time gate with `slider_start_frac: 0.2` in our training runs and `--slider-start 5` at inference.
- [x] Apply the face mask from the neutral portrait at inference (`--face-mask`).

## Stage 6 — Full evaluation, ablations, human study · all · [#8](https://github.com/husnua/CS485-project/issues/8)

- [x] Evaluated 180 portraits per emotion using the [frozen protocol](configs/test_protocol.yaml).
- [x] Completed the [anger ablations](docs/report/latex/tables/ablation.tex) and [happy control](docs/findings/2026-11-26-second-models-happy-maskedmix.md).
- [x] Completed the [blind study](docs/human_study/results.md). Of 46 respondents, 45 passed the check question.
- [x] Prepared the [tables](docs/report/latex/tables/) and qualitative comparisons.

## Stage 7 — Report and presentation · [#9](https://github.com/husnua/CS485-project/issues/9)

- [x] Presented the progress update.
- [x] Wrote the IEEE report, including the changes from the proposal and the limitations.
- [x] Checked the local PDF against the eight-page limit. See the delivery checks above for remaining work.
