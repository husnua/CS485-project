"""Generate evaluation images with the frozen protocol.

Methods
  reference      neutral prompt, no slider — the same-seed reference every other image is compared with
  prompt         emotion word in the prompt (baseline; 'calm' is the control word)
  neutral_first  neutral prompt for the first k steps, then the emotion prompt (baseline)
  slider         neutral prompt + slider LoRA at the given scales
  masked_mix     training-free baseline: neutral prompt for the first k steps, then the emotion prompt, but after
                 every step the latents outside the face mask M are reset to the neutral trajectory (blended latent
                 diffusion style; same g(t)·M idea as ours without any training)

Every run appends rows to <out>/metadata.csv (one row per image) and always makes sure the reference
images exist, so evaluate.py can pair each image with its same-seed reference.

Examples
  python -m emoslider.generate --out outputs/eval --split validation --limit-seeds 2 --method prompt --emotions angry sad
  python -m emoslider.generate --out outputs/eval --split test --method slider --lora ckpt/angry.safetensors \
      --name vanilla_angry --target angry --scales 0.5 1 1.5
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from tqdm.auto import tqdm

from .protocol import cells, load_protocol, prompt, seeds

META_FIELDS = ["path", "method", "name", "emotion", "scale", "k", "age", "gender", "seed", "split", "prompt", "ref_path",
               "dtype"]


DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def load_pipeline(protocol: dict, device: str = "cuda", dtype: str | None = None):
    """dtype defaults to the protocol (bfloat16). float16 gave random NaN/black images on the RTX 3070 (see
    docs/findings); use float32 on GPUs without bf16 (Colab T4). Never mix dtypes inside one output folder."""
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        protocol["model_id"], dtype=DTYPES[dtype or protocol["dtype"]], variant="fp16",
        safety_checker=None, requires_safety_checker=False,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _generators(seed_list):
    return [torch.Generator(device="cpu").manual_seed(s) for s in seed_list]


def _encode(pipe, text_list, negative):
    pos, neg = pipe.encode_prompt(text_list, pipe.device, 1, True, [negative] * len(text_list))
    return pos, neg


def run(
    pipe, protocol: dict, out: Path, split: str, method: str, *, emotions=("angry", "sad"), name: str | None = None, target: str | None = None,
    scales=(1.0,), k: int = 5, network=None, limit_seeds: int | None = None, batch_size: int = 4,
    cell_filter=None, mask_fn=None, slider_start: int = 0,
    phrases: dict[str, str] | None = None,
):
    """mask_fn(ref_image_paths) -> (B,1,H,W) mask tensor or None: face-only slider at inference (D10).
    slider_start: slider is off for the first n of the denoising steps (inference-time time gate g(t), metadata k).
    phrases: {slug: text} for method prompt / neutral_first: text goes into the {emotion} slot, `target` is the emotion
    it is scored as (used to find a wording SD1.5 can actually draw, e.g. for sad)."""
    out = Path(out)
    meta_path = out / "metadata.csv"
    existing = set()
    if meta_path.exists():
        with open(meta_path, newline="", encoding="utf-8") as f:
            existing = {r["path"] for r in csv.DictReader(f)}
    new_rows = []
    seed_list = seeds(protocol, split, limit_seeds)
    gen_kw = dict(num_inference_steps=protocol["steps"], guidance_scale=protocol["guidance_scale"],
                  height=protocol["image_size"], width=protocol["image_size"])
    neg = protocol["negative_prompt"]
    dtype_name = str(pipe.unet.dtype).replace("torch.", "")
    if meta_path.exists():
        with open(meta_path, newline="", encoding="utf-8") as f:
            used = {r.get("dtype") for r in csv.DictReader(f)} - {None, ""}
        if used and used != {dtype_name}:
            raise RuntimeError(f"{out} already has images made with {used}; this run uses {dtype_name}")

    def ref_path(c, s):
        return out / "images" / "reference" / f"{c.gender}_{c.age}_neutral_seed{s}.png"

    def emit(path, c, s, **kw):
        rel = path.relative_to(out).as_posix()
        if rel in existing:
            return
        existing.add(rel)
        new_rows.append(dict(path=rel, age=c.age, gender=c.gender, seed=s, split=split, dtype=dtype_name,
                             ref_path=ref_path(c, s).relative_to(out).as_posix(), **kw))

    jobs = []  # (variant dict) — expanded per cell & seed batch below
    jobs.append(dict(method="reference", name="reference", emotion="neutral", scale=0.0, k=""))
    if method == "prompt":
        jobs += [dict(method="prompt", name=f"prompt_{e}", emotion=e, scale="", k="") for e in emotions]
    elif method == "neutral_first":
        jobs += [dict(method="neutral_first", name=f"neutral_first{k}_{e}", emotion=e, scale="", k=k) for e in emotions]
    elif method == "masked_mix":
        jobs += [dict(method="masked_mix", name=f"masked_mix{k}_{e}", emotion=e, scale="", k=k) for e in emotions]
    elif method == "slider":
        assert network is not None and name and target, "slider needs --lora, --name and --target"
        jobs += [dict(method="slider", name=name, emotion=target, scale=float(sc), k=slider_start or "") for sc in scales]
    elif method != "reference":
        raise ValueError(method)

    if phrases:
        assert method in ("prompt", "neutral_first") and target, "phrases need method prompt/neutral_first and a target"
        prefix = "prompt" if method == "prompt" else f"neutral_first{k}"
        jobs = jobs[:1] + [dict(method=method, name=f"{prefix}_{slug}", emotion=target, text=text, scale="",
                                k=k if method == "neutral_first" else "") for slug, text in phrases.items()]

    todo_cells = [c for c in cells(protocol) if cell_filter is None or cell_filter(c)]
    for job in jobs:
        for c in tqdm(todo_cells, desc=job["name"]):
            for i in range(0, len(seed_list), batch_size):
                batch = seed_list[i:i + batch_size]
                if job["method"] == "reference":
                    paths = [ref_path(c, s) for s in batch]
                else:
                    tag = f"s{job['scale']}" if job["method"] == "slider" else job["emotion"]
                    paths = [out / "images" / job["name"] / f"{c.gender}_{c.age}_{tag}_seed{s}.png" for s in batch]
                text_emotion = job.get("text") or job["emotion"] if job["method"] in ("prompt", "neutral_first", "masked_mix") else "neutral"
                text = prompt(protocol, c.age, c.gender, text_emotion)
                for p, s in zip(paths, batch):
                    emit(p, c, s, method=job["method"], name=job["name"], emotion=job["emotion"],
                         scale=job["scale"], k=job["k"], prompt=text)
                if all(p.exists() for p in paths):
                    continue
                images = _generate_batch(pipe, protocol, job, c, batch, text, neg, gen_kw, k, network,
                                         mask_fn, [ref_path(c, s) for s in batch])
                for img, p in zip(images, paths):
                    p.parent.mkdir(parents=True, exist_ok=True)
                    img.save(p)

    if new_rows:
        out.mkdir(parents=True, exist_ok=True)
        write_header = not meta_path.exists()
        with open(meta_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=META_FIELDS)
            if write_header:
                w.writeheader()
            w.writerows(new_rows)
    return meta_path


def _safe_call(pipe, seed_list, retries: int = 2, before=None, **kw):
    """Run the pipeline with fresh per-seed generators; reject NaN (black) images and retry the batch."""
    for _ in range(retries + 1):
        if before is not None:
            before()
        x = pipe(output_type="pt", generator=_generators(seed_list), **kw).images
        if not torch.isnan(x).any():
            return pipe.image_processor.numpy_to_pil(x.float().permute(0, 2, 3, 1).cpu().numpy())
    raise RuntimeError(f"pipeline produced NaN images for seeds {seed_list}; try --dtype float32")


@torch.no_grad()
def _generate_batch(pipe, protocol, job, c, batch, text, neg, gen_kw, k, network, mask_fn, ref_paths):
    n = len(batch)
    if network is not None:
        network.set_multiplier(0.0)
        network.set_mask(None)
    if job["method"] == "neutral_first":
        neutral_text = prompt(protocol, c.age, c.gender, "neutral")
        pos_n, neg_e = _encode(pipe, [neutral_text] * n, neg)
        pos_e, _ = _encode(pipe, [text] * n, neg)
        switched = torch.cat([neg_e, pos_e])

        def cb(p, step, t, kw):
            if step == k - 1:  # after k steps with the neutral prompt, switch to the emotion prompt
                kw["prompt_embeds"] = switched
            return kw

        return _safe_call(pipe, batch, prompt_embeds=pos_n, negative_prompt_embeds=neg_e,
                          callback_on_step_end=cb, callback_on_step_end_tensor_inputs=["prompt_embeds"], **gen_kw)
    if job["method"] == "masked_mix":
        assert mask_fn is not None, "masked_mix needs the face mask"
        neutral_text = prompt(protocol, c.age, c.gender, "neutral")
        traj = []

        def keep(p, step, t, kw):  # neutral trajectory, latents after every step
            traj.append(kw["latents"].clone())
            return kw

        _safe_call(pipe, batch, prompt=[neutral_text] * n, negative_prompt=[neg] * n, before=traj.clear,
                   callback_on_step_end=keep, **gen_kw)
        m = torch.nn.functional.interpolate(mask_fn(ref_paths).float(), size=traj[0].shape[-2:], mode="bilinear",
                                            align_corners=False).to(traj[0].dtype)

        def mix(p, step, t, kw):
            x = kw["latents"]
            kw["latents"] = traj[step] if step < k else m * x + (1 - m) * traj[step]
            return kw

        return _safe_call(pipe, batch, prompt=[text] * n, negative_prompt=[neg] * n, callback_on_step_end=mix,
                          **gen_kw)
    if job["method"] == "slider":
        if mask_fn is not None:
            network.set_mask(mask_fn(ref_paths))
        start = int(job["k"] or 0)

        def cb_on(p, step, t, kw):
            if step == start - 1:  # slider off for the first `start` steps, then on (step-function g(t))
                network.set_multiplier(job["scale"])
            return kw

        extra = dict(callback_on_step_end=cb_on) if start else {}
        extra["before"] = lambda: network.set_multiplier(0.0 if start else job["scale"])
        try:
            return _safe_call(pipe, batch, prompt=[text] * n, negative_prompt=[neg] * n, **extra, **gen_kw)
        finally:
            network.set_multiplier(0.0)
            network.set_mask(None)
    return _safe_call(pipe, batch, prompt=[text] * n, negative_prompt=[neg] * n, **gen_kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output folder (keep it outside git, e.g. on Drive)")
    ap.add_argument("--split", default="validation", choices=["pilot", "validation", "test"])
    ap.add_argument("--method", default="reference", choices=["reference", "prompt", "neutral_first", "slider", "masked_mix"])
    ap.add_argument("--emotions", nargs="+", default=["angry", "sad"])
    ap.add_argument("--k", type=int, default=5, help="neutral_first / masked_mix: number of neutral steps")
    ap.add_argument("--lora", help="slider .safetensors")
    ap.add_argument("--name", help="method name for the slider (e.g. vanilla_angry)")
    ap.add_argument("--target", choices=["angry", "sad", "happy"], help="slider: emotion it should produce")
    ap.add_argument("--face-mask", action="store_true",
                    help="slider: apply it only inside the face mask M of the same-seed reference (SegFormer parser)")
    ap.add_argument("--slider-start", type=int, default=0, help="slider: keep it off for the first n steps")
    ap.add_argument("--scales", nargs="+", type=float, default=[0.5, 1.0, 1.5])
    ap.add_argument("--limit-seeds", type=int, help="only the first n seeds (smoke test)")
    ap.add_argument("--ages", nargs="+", type=int, help="only these ages")
    ap.add_argument("--genders", nargs="+", help="only these genders")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--dtype", choices=list(DTYPES), help="override protocol dtype (float32 on Colab T4)")
    args = ap.parse_args()

    protocol = load_protocol(args.protocol) if args.protocol else load_protocol()
    pipe = load_pipeline(protocol, dtype=args.dtype)
    network = None
    if args.method == "slider":
        from safetensors import safe_open

        from .lora import SliderNetwork

        with safe_open(args.lora, "pt") as f:
            meta = f.metadata() or {}
        network = SliderNetwork(pipe.unet, rank=int(meta.get("rank", 4)), alpha=float(meta.get("alpha", 1.0)),
                                train_method=meta.get("train_method", "noxattn"))
        network.load(args.lora)

    mask_fn = None
    if args.face_mask or args.method == "masked_mix":
        from PIL import Image

        from .metrics import FaceParser, soft_face_mask

        parser = FaceParser()

        def mask_fn(paths):  # references are generated first by run(), so they exist here
            return soft_face_mask(parser, [Image.open(p).convert("RGB") for p in paths]).to(pipe.device)

    def cell_filter(c):
        return (not args.ages or c.age in args.ages) and (not args.genders or c.gender in args.genders)

    meta = run(pipe, protocol, Path(args.out), args.split, args.method, emotions=args.emotions, name=args.name, target=args.target,
               scales=args.scales, k=args.k, network=network, limit_seeds=args.limit_seeds,
               batch_size=args.batch_size, cell_filter=cell_filter,
               slider_start=args.slider_start, mask_fn=mask_fn)
    print("metadata:", meta)


if __name__ == "__main__":
    main()
