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

| Module | What it does |
|---|---|
| `src/emoslider/protocol.py` | frozen seeds, prompt template, cells (reads `configs/test_protocol.yaml`) |
| `src/emoslider/generate.py` | reference / prompt / neutral-first / slider images + `metadata.csv` |
| `src/emoslider/lora.py` | slider LoRA with scale, spatial mask M and time gate g(t) hooks |
| `src/emoslider/train_slider.py` | vanilla Concept Slider training (L_CS); `extra_loss_fn` hook for our new loss |
| `src/emoslider/metrics.py` | face crop, age / expression classifiers, FaceNet, face parsing, LPIPS outside face, style checks |
| `src/emoslider/evaluate.py` | per-image scores, pairing with the same-seed reference, bootstrap CI, sign test, Table I |

## Working rules

- `main` is always runnable. Work on a branch (`name/short-topic`), open a PR and merge it yourself (no review required, D15) — just never break `main`.
- **No large files in git**: images, LoRA checkpoints, datasets go to the [shared Drive folder](https://drive.google.com/drive/folders/1Eeg_6k0PAXow46iNolixIANvGHwZKw2R) (DECISIONS.md D3);
  commit only the path or link.
- Clear notebook outputs before committing (`jupyter nbconvert --clear-output --inplace nb.ipynb` or `nbstripout`).
- Fix seeds and write every setting into the config; a result without its config does not count.
- Every experiment that produces a number gets a note in `docs/findings/` (template there).
- Test seeds / test models are **never** used in training (see proposal §IV).
