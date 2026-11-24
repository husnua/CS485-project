# Decisions to make

Each item: the question, options, and a suggested default. When the team decides, write the decision and date
under **Decision:** and keep the item here (so we remember *why*).

## Organisation

**D1 — Deadlines.** What are the dates of the progress report, final report, presentation/demo?
*Decision (24 Nov):* Finish ~88% by **Sunday 29 Nov 2026** and get feedback. Roadmap rewritten as a 5-day sprint.
Still open: official dates of the final report and presentation.

**D2 — Repo access.** Repo is private (`husnua/CS485-project`). Everyone sends their GitHub username to be added as
collaborator. Should the repo become public at the end (portfolio)? Does the instructor/TA need access?
*Decision (24 Nov):* Hüsnü handles adding collaborators.

**D3 — Where large files live.** Images, LoRA checkpoints, datasets cannot go into git.
Options: shared Google Drive folder (easy with Colab) · Hugging Face Hub org (versioned) · both.
*Decision (24 Nov):* Images and datasets on the shared **Google Drive**. Checkpoints: Drive during the sprint
(Colab mounts it directly); final angry/sad slider LoRAs (a few MB each) attached to a **GitHub Release**, not
committed to git history. Drive folder link: _TBD_.

**D4 — Compute & budget.** Who buys Colab Pro, how many accounts, how many compute units per phase?
Training needs L4/A100; generation & testing can run on T4.
*Decision (24 Nov):* No forced purchase. Hüsnü's laptop (RTX 3070, 8 GB) for generation, evaluation, debugging and
vanilla sliders; **Colab Pro via Hüsnü's Google AI Pro account (confirmed)** — L4/A100 — for training with the new
loss. Teammates' free Colab T4s for parallel test-set generation. No extra purchase needed; watch compute-unit usage.

**D5 — Codebase.** Fork the official `rohitgandikota/sliders` repo, or write our own small trainer with
`diffusers` + `peft` and copy the slider loss? Our loss and `g(t)·M` need deep changes either way.
*Suggested:* own trainer on diffusers/peft, official repo only as reference for L_CS and image sliders.
*Decision:*

**D15 — Team workflow.** Weekly meeting day? Who reviews PRs? Experiment tracking: W&B team vs. only findings log?
*Decision:*

## Method / evaluation

**D6 — Second (test-only) models.** Proposal requires a second age model and a second expression classifier that are
not used in training. Which ones? (e.g. age: MiVOLO or FairFace; expression: HSEmotion or a FER model).
*Decision:*

**D7 — Identity model for testing.** ArcFace is used in the training loss, so testing identity needs a different
face-recognition model (e.g. FaceNet / AdaFace). Which one?
*Decision:*

**D8 — AU model & face crop in training.** Is LibreFace usable with gradients on decoded x̂? If not, fallback
(OpenGraphAU, or expression-classifier logit). Face crop: fixed box from the neutral image vs. differentiable alignment.
Go/no-go: Thu 26 Nov evening.
*Decision:*

**D9 — Sad slider source & FACES.** Try text slider first; if it fails, image-based slider with 4–6 pairs.
Where do the pairs come from: FACES (needs application — apply now?) or curated generated images?
Note FACES licence terms (research use, images usually not publishable).
*Decision:*

**D10 — Mask M at inference.** Training uses BiSeNet on the neutral image. For a new prompt/seed at test time:
(a) run a neutral pass first and parse it, (b) parse x̂₀ at an early step, (c) cross-attention maps of face tokens.
*Suggested:* (a) for simplicity; (b) if we need single-pass generation.
*Decision:*

**D11 — Human study.** How many raters (classmates? friends?), how many image pairs each, platform (Google Forms),
randomised order, blind to method. Does the course need any approval/consent text?
*Decision:*

**D12 — Frozen test protocol.** Fix now: 30 test seeds, validation seeds (for tuning λ), training seeds/ages.
Nobody tunes on test.
*Decision:*

**D13 — "Same expression strength".** How do we match methods? By AU intensity (AU4 for angry, AU1+AU15 for sad) or
by expression-classifier probability? Then search slider scale per method to hit that level.
*Decision:*

**D14 — Tuning budget.** How many λ / τ / t-range combinations can we afford? Suggest a small grid (≈ 8–12 runs per
slider) on validation seeds, decided after measuring one training run's cost.
*Decision:*

**D16 — Scope cut order.** If time runs short, what do we drop first? Suggested order: g(t) learned → fixed;
background LPIPS term; image-based sad slider; human study size.
*Decision:*
