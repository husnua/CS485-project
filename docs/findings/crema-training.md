# CREMA-D sad slider: training provenance

The CREMA-D validation in [2026-11-26-crema-sad-validation.md](2026-11-26-crema-sad-validation.md) uses an image-based sad Concept Slider. Its trainer is [`src/emoslider/train_image_slider.py`](../../src/emoslider/train_image_slider.py), which is also used for KDEF. The exact 100-pair training configuration was preserved in the checkpoint metadata and is committed as [`configs/sliders/image_sad_crema.json`](../../configs/sliders/image_sad_crema.json). Only the image paths have been changed from the original Colab location `/content/crema_work/data/full/midpoint_v1/` to repository-relative `data/full/midpoint_v1/`. No checkpoint or CREMA-D media are included here.

## Training

Place the 100 preprocessed neutral/sad PNG pairs in `data/full/midpoint_v1/`, retaining the filenames in the config. From the repository root, with a CUDA GPU and the repository dependencies installed:

```bash
PYTHONPATH=src python -m emoslider.train_image_slider \
  --config configs/sliders/image_sad_crema.json \
  --out checkpoints/crema
```

The saved run used Stable Diffusion 1.5 from `configs/test_protocol.yaml`, rank 4, alpha 1, `noxattn`, learning rate 2e-4, 1,000 steps, seed 0, bfloat16, 512-pixel face crops and checkpoints every 250 steps. The trainer samples a neutral/sad pair and the same noise/timestep for both directions, optimizing the two denoising losses. The config lists 100 pairs.

**Reproducibility limit:** The saved checkpoint configuration and training log identify the run settings and paired filenames, but the pipeline that produced the `midpoint_v1` PNGs from CREMA-D source videos is not present in the saved materials. Obtain those exact preprocessed images before claiming a reproduced checkpoint. The validation notebook `CS485_CREMA_RunAll.ipynb` evaluates checkpoints; it does not train them.
