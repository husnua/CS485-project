# Pipeline smoke test + fp16 NaN problem
- **Who / date:** Hüsnü, 2026-11-24
- **Branch / commit:** `husnu/core-pipeline`
- **Config / notebook:** `configs/test_protocol.yaml`, `src/emoslider/{generate,evaluate,train_slider}.py`
- **Question:** does generate → evaluate → train slider run end to end on the RTX 3070 Laptop (8 GB)?
- **Setup:** validation seeds 2000–2001, age 45 only, prompt baselines (angry, sad), neutral-first k=5 (angry),
  20-step slider smoke run.

## Result
1. **SD1.5 in float16 produces random NaN (black) images** on this GPU: 8/16 samples with the classic attention
   processor, also with SDPA, different samples on every run (non-deterministic). **bfloat16: 0/16**, and faster
   (8.8 s per batch of 4 vs. 12.7 s). → protocol dtype is now `bfloat16`; `generate.py` rejects NaN images and
   retries; on a T4 (no bf16) use `--dtype float32`. One output folder must use one dtype (checked by the script).
2. OpenCV 5 removed the Haar face detector used in the pilot → pin `opencv-python<5`.
3. Evaluation runs: age (ViT), expression (ViT), FaceNet identity, LPIPS outside face, saturation / hair colour /
   face position. 4 images, so the numbers mean nothing yet, but 45W already looks older for angry and sad (as in
   Table I):

   | method | 45M | 45W | recognized |
   |---|---|---|---|
   | neutral_first5_angry | −0.29 | +1.86 | 75% |
   | prompt_angry | −0.24 | +1.42 | 75% |
   | prompt_sad | −0.18 | +1.32 | 25% |

4. Slider training: 4.1 s/step, **2.2 GB** peak memory (bf16 UNet, gradient checkpointing, batch 1) →
   1000 steps ≈ 70 min locally. Slider at scale 0 reproduces the reference image exactly (pixel diff 0.0).

## Takeaway
Pipeline works locally; vanilla Concept Slider training fits easily in 8 GB, so the extra memory for the new loss
(VAE decode + face networks) has room. Next: full vanilla angry/sad sliders, then evaluate on validation seeds.
