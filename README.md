# CS485-project — Angry, Not Older

Expression-only emotion sliders for Stable Diffusion 1.5 (CS485, Bilkent University).

**Team:** Anıl Keskin, Aral Müftüoğlu, Hüsnü Arkca, Utku Gündoğdu, Mehmet Dizdar

**Goal:** Improve Concept Sliders on SD1.5 so that an *angry* and a *sad* slider change only the facial
expression — not age, identity, hair, clothes or photo style — and so that the sad slider actually produces sad faces.
Details: [docs/proposal.pdf](docs/proposal.pdf).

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

## Working rules

- `main` is always runnable. Work on a branch (`name/short-topic`), open a PR and merge it yourself (no review required, D15) — just never break `main`.
- **No large files in git**: images, LoRA checkpoints, datasets go to the [shared Drive folder](https://drive.google.com/drive/folders/1Eeg_6k0PAXow46iNolixIANvGHwZKw2R) (DECISIONS.md D3);
  commit only the path or link.
- Clear notebook outputs before committing (`jupyter nbconvert --clear-output --inplace nb.ipynb` or `nbstripout`).
- Fix seeds and write every setting into the config; a result without its config does not count.
- Every experiment that produces a number gets a note in `docs/findings/` (template there).
- Test seeds / test models are **never** used in training (see proposal §IV).
