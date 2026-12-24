# Decisions

Each item: the question and the decision (with date and the reason). Keep decided items here so we remember *why*.
To change a decision, edit it and add a new dated line — do not delete the old one.

## Organisation

**D1 — Deadlines.**
*Decision (24 Nov):* Finish ~88% by **Sunday 29 Nov 2026** and get feedback. Roadmap is a 5-day sprint.
Still open: official dates of the final report and presentation.
*Update (25 Nov):* no day-by-day deadlines any more — the roadmap is a list of stages, each done as early as possible.

**D2 — Repo access.** Repo is private (`husnua/CS485-project`).
*Decision (24 Nov):* Hüsnü adds collaborators. Public-at-the-end: decide later.
*Update (24 Dec):* the repository is **public** (GitHub lists it as made public on 24 Nov). Links to the shared
Drive folders in this repository are visible to everyone, so KDEF and anything derived from it must stay out of them (D9).

**D3 — Where large files live.**
*Decision (24 Nov):* Images and datasets on the shared **Google Drive**. Checkpoints: Drive during the sprint
(Colab mounts it directly); final angry/sad slider LoRAs (a few MB each) attached to a **GitHub Release**, not
committed to git history.
Drive folder: https://drive.google.com/drive/folders/1Eeg_6k0PAXow46iNolixIANvGHwZKw2R

**D4 — Compute & budget.**
*Decision (24 Nov):* No extra purchase. Hüsnü's laptop (RTX 3070, 8 GB) for generation, evaluation, debugging and
vanilla sliders; **Colab Pro via Hüsnü's Google AI Pro account (confirmed)** — L4/A100 — for training with the new
loss. Teammates' free Colab T4s for parallel test-set generation. Watch compute-unit usage.

**D5 — Codebase.**
*Decision (24 Nov):* **Do not fork** `rohitgandikota/sliders`. Write our own small trainer with `diffusers` + `peft`
in `src/`; use the official repo only as a reference for the slider loss L_CS and image-based sliders (cite it).

**D17 — Report format (course guideline).**
*Given (24 Nov):* IEEE double-column template on Overleaf, ≤ 8 pages of content (references extra), abstract +
literature review required, PyTorch code, link/reference for every dataset. Contribution must be a new loss,
architecture or functionality — ours is both a new loss and a new (face-only, time-gated) slider architecture.
Changes vs. the proposal (FACES → KDEF / generated pairs) are stated in the report; the guideline says proposal
changes requested after feedback do not hurt the grade.

**D15 — Team workflow.**
*Decision (24 Nov):* PRs are **merged directly, no review required**. Still use branches + PRs (so `main` history
shows who did what), keep PRs small, and do not merge something that breaks `main`. Findings go to `docs/findings/`.
Meeting day / W&B: optional, decide if needed.

**D16 — Scope cut order.**
*Decision (24 Nov):* No formal cut list — we go **as far as time allows** in roadmap priority order
(eval pipeline → vanilla sliders → loss terms → new loss → `g(t)·M` → ablations → human study). Whatever is
unfinished on Sunday is reported as "in progress / after feedback".

## Method / evaluation

**D6 — Second (test-only) age and expression models.** Must not be used in training.
*Decision (24 Nov):*
- Age: **MiVOLO** (continuous age; strong on faces in the wild). Fallback if install fails: **FairFace** age head.
  Primary age model stays `nateraw/vit-age-classifier` (pilot, 10-year groups), so Table I stays comparable.
- Expression: **HSEmotion** (`hsemotion` package, EfficientNet trained on AffectNet, 8 classes).
  Primary stays `trpakov/vit-face-expression` (pilot).
- *Why:* both are pip-installable, PyTorch, trained on different data than the primary models, so they give a real
  second opinion; MiVOLO gives continuous age, which is more sensitive than 10-year bins.
*Update (24 Dec):* MiVOLO was not used. The second age model is the FairFace fallback
(`dima806/fairface_age_image_detection`, `evaluate.py`), which uses the same decade bins as the primary ViT.

**D7 — Identity model for testing.**
*Decision (24 Nov):* **FaceNet** (`facenet-pytorch`, InceptionResnetV1 pretrained on VGGFace2). Report cosine
similarity to the same-seed neutral image (+ share above the FaceNet verification threshold).
*Why:* ArcFace is in the training loss, so it cannot judge identity; FaceNet is a different architecture, loss and
training set, and installs with one pip command.

**D8 — AU model & face crop in training.**
*Open — answered by the Phase 3 experiment.* Go/no-go: Thu 26 Nov evening. Fallbacks in ROADMAP.

**D9 — Sad slider pairs / external expression data.**
*Decision (24 Nov):* **No FACES** (no application). Use an openly available dataset instead. Sad slider order:
1. text slider with the muscle-description prompt;
2. if it fails: image-based slider with 4–6 neutral/sad pairs of the **same person** from **KDEF** (Karolinska
   Directed Emotional Faces: 70 actors, neutral + sad + angry etc., free for non-commercial research after accepting
   its terms on the KDEF website — one person downloads, keeps it on Drive, not in git);
3. if KDEF is not usable: pairs generated with SD1.5 (same seed, sad prompt / text slider at high scale) and
   hand-picked by us.
- Note: KDEF actors are 20–30 years old, so KDEF can only show *what sad muscles look like*, not age effects — the
  optional "real faces + age" analysis from the proposal is dropped.

*Update (25 Nov):* text sad slider failed → KDEF route. Registration sent with Hüsnü's Bilkent address (his OK).
KDEF terms read: non-commercial research only; **no redistribution in any form without written consent** (so KDEF
stays on one local machine, not on the shared Drive — the team shares only the trained slider); not in apps/web
services; cite Lundqvist, Flykt & Öhman (1998); KDEF image ids in any figure (safer: no KDEF faces in the report).

**D10 — Mask M at inference.**
*Decision (24 Nov):* **(a) two-pass**: generate the slider-off image with the same prompt and seed (we generate it
anyway as the reference for evaluation), run BiSeNet on it, take face classes without hair/neck/clothes, dilate a
few pixels, blur the edge, and resize to every UNet resolution. Then generate with the slider on, using this M.
*Why:* identical to how M is made in training, so no train/test mismatch. Single-pass variant (parse x̂₀ at an early
step) only if time allows, as an extra.

**D11 — Human study.**
*Decision (24 Nov):*
- Google Forms, **~15–20 raters** (classmates/friends, not the 5 authors), ~10 minutes each.
- Two tasks: (1) single image → "Which expression? neutral / happy / sad / angry / other";
  (2) image pair (same seed, neutral vs. emotion) → "Who looks older? A / B / same".
- Compare 3 methods: emotion word in prompt, vanilla Concept Slider, ours. Include 45-year-old men.
- ~40 items per rater; method hidden, left/right and item order randomised; two form versions with different
  subsets so every item gets ≥ 7 votes.
- Short intro text: anonymous, voluntary, all faces are AI-generated, no personal data collected.
- Form ready by Sat 28; results can arrive after feedback (D16).

*Update (23 Dec), before any answer:* shorter form for sharing online: one link, **15 questions**, six versions chosen by birth month.
- 8 pairs per rater: the same face from the plain Concept Slider + g·M and from ours, at matched expression strength (4 angry, 4 sad) →
  "Who looks older? A / B". Direct comparison instead of neutral vs. emotion, because it answers our main claim with fewer raters;
  forced choice, because the pairs are very similar.
- 6 single images (prompt, Concept Slider + g·M, ours × angry, sad) → "Which expression?". 1 check question (25 vs. 65 years); raters
  who miss it are excluded.
- Faces are drawn at random from the test seeds, only where a face is detected for every method; seed 1017 is left out (split picture
  with two people).
- **Target 60 raters, at least 30.** Simulated chance to show the effect if the plain slider is chosen as older in 60% / 65% of the
  pairs: 48% / 86% with 30 raters, 71% / 97% with 60.
- Tools: `src/emoslider/human_study.py`, `tools/create_human_study_form.gs`; answer key `docs/human_study/key.csv` (do not show it to
  raters). `sad_study.py` / `create_study_forms.gs` used the old sad slider and are not used for this study.

*Result (24 Dec):* stopped at **46 raters** (45 used, 1 missed the check question), below the target of 60 but above the minimum of 30. The answers were
analysed once, with the rules fixed before. The plain slider's face is judged older in **68% [57, 78]** of the choices (sad 71% [56, 85]; angry 65% [49, 79],
which includes 50%). More raters would hardly help: the uncertainty comes mostly from the 48 faces (simulated interval with 60 raters: [58, 78]).
Files: `docs/human_study/results.md`, `answers.csv` (anonymous), `answers_long.csv`.

**D12 — Frozen seed protocol.**
*Decision (24 Nov):* Yes. Written to [`configs/test_protocol.yaml`](configs/test_protocol.yaml): test seeds 1000–1029,
validation seeds 2000–2019, training seeds 10000+; pilot seeds 0–9 reused nowhere new. Nobody tunes on test.

**D13 — "Same expression strength".**
*Decision (24 Nov):* Match on the **primary expression classifier** (`trpakov/vit-face-expression`): mean
probability of the target emotion over the validation seeds. For each method, sweep slider scale on validation seeds
and pick the scale where that mean reaches the target level (**0.6** for angry and sad; lower it if a baseline cannot
reach it, and report that). Then run test seeds at that scale. Also report the fixed scales 0.5 / 1 / 1.5.
*Why:* LibreFace AUs are inside our training loss, so matching on them would favour our method. HSEmotion stays
an independent check. AU values are still reported, marked as "also used in training".

**D14 — Tuning budget.**
*Decision (24 Nov):* Short runs on validation seeds, one slider at a time, staged:
1. AU term: τ × λ_AU → 3 runs;
2. with the best, add λ_id, λ_attr, λ_bg one at a time, 2 values each → 6 runs;
3. one final full-length run per slider with the best values.

≈ 10 runs per slider, ~20 total. Short-run length is set Thu 26 after timing one run; if one run takes > 1 h on
Colab, halve the grid (2 values for τ × λ_AU, 1 value for the others).

## Implementation notes (24 Nov, first code)

**D18 — dtype.** Protocol dtype changed float16 → **bfloat16**: float16 gave random NaN/black images on the RTX 3070
(see `docs/findings/2026-11-24-pipeline-smoke-test.md`). T4 (no bf16): `--dtype float32`. One output folder = one dtype.

**D19 — Small deviations from earlier decisions.**
- D5: the slider LoRA is our own ~100-line module (`src/emoslider/lora.py`) instead of `peft`, so the
  `g(t)·M` gating of Phase 5 is a one-line change. Still pure PyTorch + diffusers.
- D10 / proposal: face parsing uses the **SegFormer face parser trained on CelebAMask-HQ**
  (`jonathandinu/face-parsing`, Hugging Face) instead of the original BiSeNet checkpoint (Google-Drive-only weights).
  Same 19 CelebAMask-HQ labels; hair stays outside the face mask. Cite it in the report instead of / next to BiSeNet.
- Face crop for classifiers: OpenCV Haar detector with 20% padding, exactly as in the pilot (`opencv-python<5`).
