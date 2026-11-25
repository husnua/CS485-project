# CS485-project — Angry, Not Older

Expression-only emotion sliders for Stable Diffusion 1.5 (CS485, Bilkent University).

**Team:** Anıl Keskin, Aral Müftüoğlu, Hüsnü Arkca, Utku Gündoğdu, Mehmet Dizdar

**Goal:** Improve Concept Sliders on SD1.5 so that an *angry* and a *sad* slider change only the facial
expression — not age, identity, hair, clothes or photo style — and so that the sad slider actually produces sad faces.
Details: [docs/proposal.pdf](docs/proposal.pdf).

Course guideline: final report in IEEE double-column format (Overleaf), ≤ 8 pages + references, with abstract and
literature review; code in PyTorch (this repo). See DECISIONS.md D17.

## Documents

| File | What it is |
|---|---|
| [ROADMAP.md](ROADMAP.md) | Phases, tasks, owners, milestones |
| [DECISIONS.md](DECISIONS.md) | Open questions the team must decide (and the decisions once made) |
| [docs/findings/](docs/findings/) | Experiment log: one short note per experiment / finding |

## Repository layout

```
configs/     training / evaluation configs (yaml)
docs/        proposal, findings log, report drafts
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

### Independent sadness evaluation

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

The study command creates two form versions with 20 sadness-section questions each. Use the images
and `questions.csv` in A and B when building the corresponding Google Forms. Keep `private_key.csv`
with the organizers. Each version has 9 edited-expression items, 2 neutral controls and 9
age comparisons. Combine with the angry section for the full D11 study, use a neutral title,
disable email collection, and split 15–20 volunteers across versions (at least 7 per version).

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
| `src/emoslider/losses.py` | **loss-term registry — add AU / identity / attribute / LPIPS terms here** (issues #3–#5) |

### Adding a loss term (issues #3, #4, #5)

1. Implement the class in `src/emoslider/losses.py` (replace the `_Todo` stub): `setup(device)` loads the frozen
   network, `__call__(b)` returns a scalar from `b.x_on` / `b.x_off` / `b.crops(224)` / `b.masks`.
2. Build the portrait cache once: `python -m emoslider.train_data --out CACHE --n 400`
3. Set its λ in `configs/sliders/new_angry_example.yaml` (`xhat.terms`) and run a short test:
   `python -m emoslider.train_slider --config configs/sliders/new_angry_example.yaml --out CKPT --steps 20`
   — the log shows `loss_<term>` and peak memory.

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
