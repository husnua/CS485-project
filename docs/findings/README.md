# Findings log

One file per experiment or finding: `YYYY-MM-DD-short-name.md`. Keep it short; copy this template.

```markdown
# <title>
- **Who / date:**
- **Branch / commit:**
- **Config / notebook:**
- **Question:** what were we trying to find out?
- **Setup:** model, seeds, steps, scale, λ's, data …
- **Result:** numbers (table) + 2–4 example images (link to Drive)
- **Takeaway:** what we conclude, what we do next
```

## Index

| Date | Finding | Who |
|---|---|---|
| 2026-10 | Pilot (proposal Table I): angry/sad make faces older; sad recognized 0/60 | all |
| 2026-11-24 | [Pipeline smoke test, fp16 → bf16](2026-11-24-pipeline-smoke-test.md) | Hüsnü |
| 2026-11-24 | [Vanilla angry slider ages faces more than the prompt](2026-11-24-vanilla-angry-slider.md) | Hüsnü |
| 2026-11-25 | [Sad text slider fails; angry without kept words](2026-11-25-vanilla-sad-and-simple-sliders.md) | Hüsnü |
| 2026-11-25 | [KDEF sad slider works but copies KDEF look; loss terms + λ probe](2026-11-25-loss-terms-and-kdef.md) | Hüsnü |
| 2026-11-25 | [Our loss (method A): sad 63% recognized without aging; angry no gain (early-step changes)](2026-11-25-method-A-validation.md) | Hüsnü |
| 2026-11-25 | [Slider off for the first 5 steps: same expression, identity 0.38→0.60, LPIPS-out 0.43→0.13](2026-11-25-inference-time-gate.md) | Hüsnü |
| 2026-11-25 | [Gate + face mask at inference: 65% angry, identity 0.58, LPIPS-out 0.09; aging remains](2026-11-25-face-mask-and-gate.md) | Hüsnü |
| 2026-11-25 | [Full method + gate: at matched anger, age shift +0.21 vs. +0.46 (gated vanilla)](2026-11-25-full-method-with-gate.md) | Hüsnü |
| 2026-11-25 | [Trained with gate: at 64% anger, age +0.16 vs. +0.36 (vanilla g·M) / +0.47 (Concept Slider); sad open](2026-11-25-trained-gate.md) | Hüsnü |
| 2026-11-25 | [TEST, angry: Δage +0.12 (ours) vs. +0.34 (Concept Slider + g·M) at 64% recognition](2026-11-25-test-angry.md) | Hüsnü |
| 2026-11-25 | [TEST ablations: gate is the biggest part; attribute term removes aging; lpips_outside redundant with M](2026-11-25-test-ablations.md) | Hüsnü |
| 2026-11-25 | [TEST, sad: HSEmotion recognizes 64.4% for ours and 65.6% for KDEF](2026-11-25-sad-hsemotion.md) | Utku's evaluation branch |
| 2026-11-25 | [Validation, sad: landmark transfer improves identity with a loss in recognition](2026-11-25-sad-expression-transfer.md) | Utku's evaluation branch |
| 2026-11-25 | [Validation pilot, sad: two- and three-step slider delays on 12 portraits](2026-11-25-sad-short-gate.md) | Utku's evaluation branch |
| 2026-11-26 | [TEST: second age/expression models confirm the ranking (ours +0.00 vs. +0.18 FairFace); happy does not age; masked mixing is weak](2026-11-26-second-models-happy-maskedmix.md) | Hüsnü |
| 2026-11-26 | [CREMA-D sad validation: weak sadness across four scales, identity decreases as scale rises](2026-11-26-crema-sad-validation.md) | Anıl |
| 2026-12-23 | [TEST, sad: "weeping, sorrowful" text slider + g·M: 55% recognized at identity 0.64 (old slider 62% at 0.24, prompt 10%); our loss cuts Δage from +0.49 to +0.16 at the same sadness](2026-12-23-sad-search.md) | Hüsnü |
