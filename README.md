# CS485-project — Angry, Not Older

Expression-only emotion sliders for Stable Diffusion 1.5 (CS485, Bilkent University).

**Team:** Anıl Keskin, Aral Müftüoğlu, Hüsnü Arkca, Utku Gündoğdu, Mehmet Dizdar

We trained two LoRA sliders to change a portrait's expression while keeping the person's apparent age, identity and surroundings as close as possible to the neutral portrait.

[Read the report (PDF)](docs/report/CS485-Angry-Not-Older_draftv3.pdf) · [LaTeX source](docs/report/latex/main.tex) · [Human study](docs/human_study/results.md) · [Proposal](docs/proposal.pdf)

## Test results

Each row compares a Concept Slider with our slider. Both use the same time gate and face mask at inference.

| Expression | Scale (baseline → ours) | ViT recognition | Mean signed age shift (bins) | Mean absolute age shift (bins) |
|---|---|---|---|---|
| [Anger](configs/sliders/new_angry_g.yaml) | 2 → 2 | 64% → 64% | +0.34 → +0.12 | 0.46 → 0.36 |
| [Sadness](configs/sliders/new_sad_text_g.yaml) | 1.5 → 2.25 | 61% → 57% | +0.49 → +0.16 | 0.54 → 0.39 |

Recognition uses all 180 portraits per emotion. Signed shifts follow Table IV and use each method's detected pairs.
On the 157 pairs per emotion with valid age estimates for both methods, the mean signed shift fell by 66% for anger and 67% for sadness.
Counting both younger and older predictions as changes, the reductions were 22% and 27%.

Only our anger slider used the gate during training, so the anger comparison cannot isolate the effect of the loss.
Both sadness sliders used the training gate and the phrase “weeping, sorrowful”. The [validation search](docs/findings/2026-12-23-sad-search.md) explains why we chose it.

In the blind study, 45 raters chose the baseline portrait as older in 68% of 360 comparisons (95% CI 57–78%).
For anger alone the interval included 50% (49–79%).

## Documents

| File | What it is |
|---|---|
| [ROADMAP.md](ROADMAP.md) | Phases, tasks, owners, milestones |
| [DECISIONS.md](DECISIONS.md) | Open questions the team must decide (and the decisions once made) |
| [docs/findings/](docs/findings/) | Experiment log: one short note per experiment / finding |

## Repository layout

```
configs/     training / evaluation configs (yaml)
docs/        proposal, findings, human study, IEEE report and source
tools/       experiment scripts and report figures
notebooks/   Colab notebooks (commit with outputs cleared)
src/         reusable code: generation, evaluation metrics, losses, slider training
```

## Quickstart

```bash
# 1. environment (torch with CUDA first; Colab already has it)
pip install -r requirements.txt
pip install --no-deps facenet-pytorch
export PYTHONPATH=src            # PowerShell: $env:PYTHONPATH="src"   Colab: sys.path.insert(0, "src")

# 2. baselines + references on validation seeds (smoke test: --limit-seeds 2 --ages 45)
python -m emoslider.generate --out OUT --split validation --method prompt --emotions angry sad calm
python -m emoslider.generate --out OUT --split validation --method neutral_first --k 5 --emotions angry sad

# 3. train a vanilla Concept Slider (~70 min on an RTX 3070, 2.2 GB VRAM)
python -m emoslider.train_slider --config configs/sliders/vanilla_angry.yaml --out CKPT

# 4. images with the slider at several scales (scale 0 == reference image)
python -m emoslider.generate --out OUT --split validation --method slider \
    --lora CKPT/vanilla_angry.safetensors --name vanilla_angry --target angry --scales 0.5 1 1.5

# 5. score everything in OUT and write summary.csv / pooled.csv / table1.md
python -m emoslider.evaluate --out OUT
```

`OUT` / `CKPT` live outside git (Drive on Colab). One `OUT` folder = one split and one dtype.

### Earlier KDEF pilot and independent sadness evaluation

Use the existing `test_colab` folder from the shared Drive with its original `metadata.csv` and
generated images for `reference`, `prompt_sad`, `image_sad` (1.5) and `new_sad_A` (2.0).
From the repository root, with `PYTHONPATH=src`, run:

```bash
mkdir -p checkpoints
curl -fL https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/main/models/affectnet_emotions/onnx/enet_b0_8_best_vgaf.onnx -o checkpoints/enet_b0_8_best_vgaf.onnx
python -m emoslider.evaluate_sad --out /path/to/test_colab
python -m emoslider.sad_study --out /path/to/test_colab --dest outputs/sad_study
```

The scorer validates the frozen test subjects and model checksum, then writes
`hsemotion_sad_images.csv` and `hsemotion_sad_summary.csv` in the test folder. Recognition is
the fraction of all portraits classified as sad. Undetected faces count as unrecognized.
The model runs locally with OpenCV DNN using the authors' RGB preprocessing.
[HSEmotion inference code](https://github.com/av-savchenko/hsemotion-onnx/blob/main/hsemotion_onnx/facial_emotions.py).

The study command creates the two 20-question versions of the early sadness pilot.
The [reported study](docs/human_study/results.md) used six versions with 15 questions each.
Of 46 responses, 45 passed the check question.

### Sadness expression transfer experiment

This inference experiment takes the same-seed neutral and `new_sad_A@2` renders. It maps the
slider's brow and mouth shape into the neutral portrait, then transfers local luminance detail
while preserving reference chroma and background. A missing face returns the neutral reference
and is counted in the evaluation. Run in a separate environment with the project dependencies
and `opencv-contrib-python-headless==4.12.0.88` as the single OpenCV package.
The fitter uses the [OpenCV LBF landmark weights](https://github.com/kurnianggoro/GSOC2017/blob/master/data/lbfmodel.yaml).

```bash
python tools/validate_sad_transfer.py --out /path/to/val_colab --dest outputs/sad_transfer_val --landmarks /path/to/lbfmodel.yaml --region features
python tools/validate_sad_transfer.py --out /path/to/val_colab --dest outputs/sad_transfer_inner_val --landmarks /path/to/lbfmodel.yaml --region inner_face
```

For the frozen test comparison, use `--split test --out /path/to/test_colab` and a fresh
destination for each region. Pass `--hse-model checkpoints/enet_b0_8_best_vgaf.onnx` to score
the same face crops with the independent expression classifier. Each destination contains
the corrected portraits and a per-image `scores.csv`.

| Module | What it does |
|---|---|
| `src/emoslider/protocol.py` | frozen seeds, prompt template, cells (reads `configs/test_protocol.yaml`) |
| `src/emoslider/generate.py` | reference / prompt / neutral-first / slider images + `metadata.csv` |
| `src/emoslider/lora.py` | slider LoRA with scale, spatial mask M and time gate g(t) hooks |
| `src/emoslider/train_slider.py` | vanilla Concept Slider training (L_CS); `extra_loss_fn` hook for our new loss |
| `src/emoslider/metrics.py` | face crop, age / expression classifiers, FaceNet, face parsing, LPIPS outside face, style checks |
| `src/emoslider/evaluate.py` | per-image scores, pairing with the same-seed reference, bootstrap CI, sign test, Table I |
| `src/emoslider/train_data.py` | neutral training portraits (train ages, seeds 10000+) cached with latents, face box, face mask |
| `src/emoslider/xhat.py` | **new loss machinery**: x̂₀ with slider on/off → VAE decode with gradients → calls the loss terms |
| `src/emoslider/train_image_slider.py` | image-based slider from neutral/emotion pairs of the same person (KDEF, D9) — keep KDEF local, never share it |
| `src/emoslider/au.py`, `arcface.py`, `train_attr.py` | training-only networks of the loss: LibreFace AU, ArcFace IR101, CelebA attribute classifier |
| `src/emoslider/probe_grads.py` | gradient norm of every loss term on the slider → λ |
| `src/emoslider/losses.py` | AU, identity, attributes, outside-face LPIPS and face color terms |

### Training our sliders

Build the neutral portrait cache with `python -m emoslider.train_data --out CACHE --n 400`.
Set `CS485_PORTRAITS` to the cache directory and `CS485_ATTR_CKPT` to the trained attribute classifier checkpoint.
With the loss networks available, run:

```bash
python -m emoslider.train_slider --config configs/sliders/new_angry_g.yaml --out CKPT
python -m emoslider.train_slider --config configs/sliders/new_sad_text_g.yaml --out CKPT
```

For the 25-step evaluation, generate the neutral references first and use `--slider-start 5 --face-mask` with the scales above.

## Running long jobs on Colab (queue)

Long trainings run on Colab Pro (L4/A100) through a small queue on the shared Drive (`cs485_project/`):

- `code_snapshot/` — copy of `src/`, `configs/`, `requirements.txt` (`tools/sync_code_to_drive.sh` from a machine with
  Google Drive for desktop; no git push needed)
- `colab_queue/*.sh` — jobs, run in alphabetical order; `colab_queue/done/<job>.log` has the output and `EXIT <code>`;
  `colab_queue/HEARTBEAT` shows what is running; an empty file `colab_queue/STOP` stops the runner
- the runner cell (in the Colab notebook) copies `code_snapshot/` to `/content/work`, sets `PYTHONPATH=src` and `P`
  (the shared folder) and runs each job with bash
- outputs: `checkpoints/` (sliders, `attr_resnet18.pt`), `checkpoints/new/` (our method), `val_colab/` (validation
  comparison), `train_portraits/` (neutral training portraits for the x̂₀ loss)
- KDEF is **not** in the shared folder (no redistribution): jobs unzip it from Hüsnü's private Drive onto the VM only.

## Working rules

- `main` is always runnable. Work on a branch (`name/short-topic`), open a PR and merge it yourself (no review required, D15) — just never break `main`.
- **No large files in git**: images, LoRA checkpoints, datasets go to the [shared Drive folder](https://drive.google.com/drive/folders/1Eeg_6k0PAXow46iNolixIANvGHwZKw2R) — [`checkpoints/`](https://drive.google.com/drive/folders/10zUodHobpC46hrMbU54B0Nc3qZE1tqqy), [`results/`](https://drive.google.com/drive/folders/1JgcKWeV147Wzzq_aBbZkdBTaYEhiRjQt) (DECISIONS.md D3);
  commit only the path or link.
- Clear notebook outputs before committing (`jupyter nbconvert --clear-output --inplace nb.ipynb` or `nbstripout`).
- Fix seeds and write every setting into the config; a result without its config does not count.
- Every experiment that produces a number gets a note in `docs/findings/` (template there).
- Test seeds / test models are **never** used in training (see proposal §IV).
