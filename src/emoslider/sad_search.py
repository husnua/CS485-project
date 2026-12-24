"""Search for a working sad slider: different fixes and parameter variants, compared on the same validation portraits.

  python -m emoslider.sad_search STAGE --out $P/sad_search --ckpt $P/checkpoints

Why sad fails so far (docs/findings/2026-11-25-*sad*): the word "sad" barely changes SD1.5's faces, so a text slider has
nothing to amplify; the 6 KDEF pairs bring their photo look (skin colour, identity); the gate that protects identity
removes the expression. One stage or family per cause (settings: configs/sad_search/search.yaml):

  screen     which wording can SD1.5 draw as sad? (no training)  → phrases.json (best two)
  inference  existing sad sliders with earlier gates / face mask / stronger AU weight (no training)
  pairs      neutral/sad pairs made by SD1.5 itself, filtered by the TRAINING networks (AU, ArcFace, attributes)
  train      --family text | kdef | synth : new sliders (skips finished ones), then images for them
             (*_au / text_p1_s3 push only AU1 + AU15: with all three AUs the loss mostly finds AU4, an angry-looking frown)
  report     table of everything on the search seeds 2000-2009, picks the best sliders → report.md, best.json
  inference2 round 2: the text sliders stronger / with an earlier gate (no training)
  confirm    best rows (and the current result) on all 20 validation seeds; report on the unseen seeds 2010-2019

  final      one winner by a fixed rule (highest `sad` within the limits on all 20 validation seeds) → its test images
             in --test-out, → final.json
  control    the winner's wording, gate and mask with a plain Concept Slider (no loss of ours) → control_val.md, control_test.md

Every stage can be re-run after a disconnect: finished images, sliders and pairs are skipped. Only `final` and `control`
touch the test seeds, once each; nothing is chosen on them.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from .protocol import REPO_ROOT, Cell, load_protocol, train_seeds

CONFIG = REPO_ROOT / "configs" / "sad_search" / "search.yaml"
SEARCH_SEEDS = 10  # first 10 validation seeds; the other 10 are only used by `confirm`


def load_cfg():
    with open(CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------------------------- expression / preservation scores
def _to_tensor(imgs, size):
    return torch.stack([torch.from_numpy(np.asarray(i.convert("RGB").resize((size, size), Image.BICUBIC),
                                                    dtype=np.float32) / 127.5 - 1).permute(2, 0, 1) for i in imgs]).cuda()


@torch.no_grad()
def au_gain(net, neutral, emotion, target, cap=2.0):
    """Mean gain of the target emotion's AUs (each capped, so one extreme AU cannot win), per pair of face crops.
    For sad the brow lowerer AU4 is capped lower: alone it is an angry frown; AU1 / AU15 make the face sad."""
    from .au import EMOTION_AUS, au_index

    idx = [au_index(a) for a in EMOTION_AUS[target]]
    caps = torch.tensor([0.7 if target == "sad" and k == 4 else cap for k in EMOTION_AUS[target]], device="cuda")
    f = lambda x: torch.minimum(net(_to_tensor(x, 224))[:, idx].float(), caps).cpu().numpy()
    return (f(emotion) - f(neutral)).mean(1)


def clearest_kdef(root, target, n):
    """KDEF ids with the clearest target expression (LibreFace, a training network), n/2 women and n/2 men."""
    from . import metrics as M
    from .au import load_au_model
    from .train_image_slider import kdef_pairs

    ids = sorted(p.name[1:] for p in Path(root).iterdir() if p.is_dir() and p.name.startswith("A"))
    net, rows = load_au_model("cuda"), []
    for i in ids:
        p = kdef_pairs(root, [i], target)[0]
        if not all(Path(p[k]).exists() for k in ("neutral", "emotion")):
            continue
        im = [Image.open(p[k]).convert("RGB") for k in ("neutral", "emotion")]
        box = [M.face_box(x) for x in im]
        if None in box:
            continue
        a, b = (x.crop(bb) for x, bb in zip(im, box))
        rows.append((i, float(au_gain(net, [a], [b], target)[0])))
    rows.sort(key=lambda r: -r[1])
    out = [i for s in "FM" for i, _ in [r for r in rows if r[0].startswith(s)][:n // 2]]
    if len(out) < n:
        raise RuntimeError(f"only {len(out)} usable KDEF people in {root}")
    return out


# ------------------------------------------------------------------------------------- image generation
class Generator:
    """One pipeline for many variants: the LoRA weights are swapped instead of reloading SD1.5."""

    def __init__(self, out: Path):
        from . import generate as G
        from .lora import SliderNetwork
        from .metrics import FaceParser, soft_face_mask

        self.G, self.out, self.protocol = G, out, load_protocol()
        self.pipe = G.load_pipeline(self.protocol)
        self.net = SliderNetwork(self.pipe.unet, rank=4, alpha=1.0, train_method="noxattn")
        parser = FaceParser()
        self.mask_fn = lambda paths: soft_face_mask(parser, [Image.open(p).convert("RGB") for p in paths]).to("cuda")

    def load(self, lora):
        from safetensors import safe_open

        with safe_open(str(lora), "pt") as f:
            m = f.metadata() or {}
        got = (int(m.get("rank", 4)), float(m.get("alpha", 1.0)), m.get("train_method", "noxattn"))
        if got != (4, 1.0, "noxattn"):
            raise ValueError(f"{lora}: LoRA layout {got} differs from the search network")
        self.net.load(lora)

    def slider(self, name, lora, start, mask, scales, n_seeds):
        self.load(lora)
        self.G.run(self.pipe, self.protocol, self.out, "validation", "slider", name=name, target="sad", scales=scales,
                   network=self.net, limit_seeds=n_seeds, mask_fn=self.mask_fn if mask else None, slider_start=start)

    def phrases(self, phrases, n_seeds):
        self.G.run(self.pipe, self.protocol, self.out, "validation", "prompt", target="sad", phrases=phrases,
                   network=self.net, limit_seeds=n_seeds)


def evaluate(out: Path):
    torch.cuda.empty_cache()
    subprocess.run([sys.executable, "-m", "emoslider.evaluate", "--out", str(out)], check=True)


# ------------------------------------------------------------------------------------- results table
def table(out: Path, seed_min=None, seed_max=None) -> pd.DataFrame:
    p = pd.read_csv(out / "paired.csv")
    if seed_min is not None:
        p = p[(p["seed"] >= seed_min) & (p["seed"] <= seed_max)]
    p["scale"] = p["scale"].fillna("").astype(str)
    face = p["face_detected"].fillna(False).astype(bool)
    for c in ("recognized", "recognized2"):
        p[c] = p[c].astype(str).eq("True") & face      # no face = not recognized
    p["both"] = p["recognized"] & p["recognized2"]
    p["as_angry"] = ((p["expr_top1"] == "angry") * 1.0 + (p["expr2_top1"] == "angry")) / 2  # the usual confusion
    p["no_face"] = ~face
    g = p.groupby(["name", "scale"])
    t = g[["recognized", "recognized2", "both", "as_angry", "identity_cos", "d_age_bin", "d_age2_bin", "skin_dE", "lpips_outside_face",
           "no_face", "d_au1", "d_au4", "d_au15"]].mean()
    t.insert(0, "n", g.size())
    t.insert(1, "sad", (t["recognized"] + t["recognized2"]) / 2)
    return t.reset_index()


def add_ok(t: pd.DataFrame, lim: dict) -> pd.DataFrame:
    t["ok"] = ((t["identity_cos"] >= lim["identity_cos_min"]) & (t["skin_dE"] <= lim["skin_dE_max"])
               & (t["d_age_bin"].abs() <= lim["abs_d_age_max"]) & (t["d_age2_bin"].abs() <= lim["abs_d_age_max"])
               & (t["no_face"] <= lim["no_face_max"]))
    return t.sort_values(["ok", "sad"], ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------------------------- stages
def screen(a, cfg):
    Generator(a.out).phrases(cfg["phrases"], a.seeds)
    evaluate(a.out)
    t = table(a.out, 2000, 2000 + a.seeds - 1)
    t = t[t["name"].isin([f"prompt_{s}" for s in cfg["phrases"]])].sort_values("sad", ascending=False)
    if len(t) < len(cfg["phrases"]):
        raise RuntimeError("some phrases have no scores")
    print(t.round(3).to_string(index=False))
    slugs = [n[len("prompt_"):] for n in t["name"]][:2]
    (a.out / "phrases.json").write_text(json.dumps([cfg["phrases"][s] for s in slugs], indent=1), encoding="utf-8")
    print("best wordings:", slugs)


def lora_file(a, v):
    return a.out / "checkpoints" / v["search_lora"] if "search_lora" in v else a.ckpt / v["lora"]


def inference(a, cfg, key="inference"):
    gen = Generator(a.out)
    for v in cfg[key]:
        lora = lora_file(a, v)
        gen.slider(v["name"], lora, v["start"], v["mask"], v["scales"], a.seeds)
    del gen
    evaluate(a.out)


def inference2(a, cfg):
    inference(a, cfg, "inference2")


def variant(a, cfg, name):
    """(lora, start, mask) of a search row."""
    if name in cfg["sliders"]:
        return a.out / "checkpoints" / f"{name}.safetensors", cfg["sliders"][name]["start"], cfg["new_slider_eval"]["mask"]
    v = next(v for v in cfg["inference"] + cfg["inference2"] if v["name"] == name)
    return lora_file(a, v), v["start"], v["mask"]


def best_phrases(a):
    f = a.out / "phrases.json"
    if not f.exists():
        raise FileNotFoundError(f"{f}: run the screen stage first")
    return json.loads(f.read_text(encoding="utf-8"))


@torch.no_grad()
def pairs(a, cfg):
    """Candidates per training portrait (train ages, seeds 10000+): two wordings after k neutral steps, and the
    existing AU×3 slider with an early gate. Keep the clearest sad one that is still the same person."""
    from . import metrics as M
    from .arcface import embed, load_arcface
    from .au import load_au_model
    from .train_attr import load_attr_net

    root = a.out / "pairs"
    if (root / "pairs.json").exists():
        print("pairs exist, skipped")
        return
    (root / "images").mkdir(parents=True, exist_ok=True)
    p1, p2 = best_phrases(a)
    gen = Generator(a.out)
    gen.load(a.ckpt / "new/new_sad_A_au3.safetensors")
    G, pr = gen.G, gen.protocol
    kw = dict(num_inference_steps=pr["steps"], guidance_scale=pr["guidance_scale"], height=pr["image_size"],
              width=pr["image_size"])
    ages, sexes = pr["train_ages"], pr["train_genders"]
    items = [(s, ages[(i // 2) % len(ages)], sexes[i % 2]) for i, s in enumerate(train_seeds(pr, a.portraits))]
    jobs = {"neutral": dict(method="reference"), "p1k2": dict(method="neutral_first", text=p1, k=2),
            "p1k4": dict(method="neutral_first", text=p1, k=4), "p2k2": dict(method="neutral_first", text=p2, k=2),
            "au3": dict(method="slider", scale=2.0, k=2)}
    path = lambda s, j: root / "images" / f"{s}_{j}.png"
    for n, (s, age, sex) in enumerate(items):
        for j, job in jobs.items():
            if path(s, j).exists():
                continue
            text = G.prompt(pr, age, sex, job.get("text", "neutral"))
            img = G._generate_batch(gen.pipe, pr, job, Cell(age, sex), [s], text, pr["negative_prompt"], kw,
                                    job.get("k", 0), gen.net, None, [None])[0]
            img.save(path(s, j))
        if n % 10 == 0:
            print(f"candidates {n}/{len(items)}", flush=True)
    del gen
    torch.cuda.empty_cache()

    au, arc, attr = load_au_model("cuda"), load_arcface("cuda"), load_attr_net(os.environ["CS485_ATTR_CKPT"])
    rows = []
    for s, age, sex in items:
        ref = Image.open(path(s, "neutral")).convert("RGB")
        box = M.face_box(ref)
        if box is None:
            continue
        c0 = ref.crop(box)
        for j in list(jobs)[1:]:
            img = Image.open(path(s, j)).convert("RGB")
            if M.face_box(img) is None:
                continue
            c1 = img.crop(box)
            e = embed(arc, _to_tensor([c0, c1], 112))
            q = attr(_to_tensor([c0, c1], 128)).sigmoid()
            rows.append(dict(seed=s, sex=sex, age=age, source=j, gain=float(au_gain(au, [c0], [c1], "sad")[0]),
                             arcface=float((e[0] * e[1]).sum()), attr=float((q[0] - q[1]).abs().max()),
                             color=float(np.linalg.norm(np.asarray(c0, float).mean((0, 1)) - np.asarray(c1, float).mean((0, 1))))))
    d = pd.DataFrame(rows)
    d.to_csv(root / "candidates.csv", index=False)
    good = d[(d["arcface"] >= 0.45) & (d["attr"] <= 0.35) & (d["color"] <= 20)]
    good = good.sort_values("gain", ascending=False).drop_duplicates("seed")
    pick = pd.concat([good[good["sex"] == x].head(a.pairs // 2) for x in sexes])
    print(d.groupby("source")[["gain", "arcface", "attr", "color"]].mean().round(3))
    print(pick.round(3).to_string(index=False))
    if len(pick) < a.pairs or pick["gain"].min() < 0.2:
        print("WARNING: few or weak pairs; look at candidates.csv before trusting the synth sliders")
    if len(pick) < 6:
        raise RuntimeError(f"only {len(pick)} usable pairs")
    (root / "pairs.json").write_text(json.dumps(
        [dict(neutral=f"images/{r.seed}_neutral.png", emotion=f"images/{r.seed}_{r.source}.png") for r in pick.itertuples()],
        indent=1), encoding="utf-8")
    w = Image.new("RGB", (len(pick) * 128, 256))
    for i, r in enumerate(pick.itertuples()):
        for y, j in enumerate(("neutral", r.source)):
            w.paste(Image.open(path(r.seed, j)).resize((128, 128)), (i * 128, y * 128))
    w.save(root / "pairs_preview.jpg", quality=90)


def slider_config(name, cfg, phrases, v=None):
    v = v or cfg["sliders"][name]
    c = copy.deepcopy({**cfg["base"], **cfg["kinds"][v["kind"]], "name": name})
    if v["kind"] == "text":
        c["positive"] = v["positive"].format(phrase1=phrases[0], phrase2=phrases[1])
        c["negative"] = v.get("negative", c["negative"])
        c["slider_start_frac"] = v["start"] / 25
    else:
        c["t_min"], c["t_max"] = 0, round(1000 * (1 - v["start"] / 25))
        c.update({k: v[k] for k in ("scale_min", "scale_max") if k in v})
    if v.get("plain"):  # Concept Slider loss only
        del c["xhat"]
        return c
    if "au" in v:
        c["xhat"]["terms"]["au"]["lambda"] = v["au"]
    if "aus" in v:
        c["xhat"]["terms"]["au"]["aus"] = v["aus"]
    c["xhat"]["t_max"] = v.get("xhat_t_max", c["xhat"]["t_max"])
    return c


def train(a, cfg):
    from . import train_image_slider, train_slider

    os.environ["SAD_SEARCH"] = str(a.out)
    names = [n for n, v in cfg["sliders"].items() if v["kind"] == a.family and (not a.only or n in a.only)]
    ck = a.out / "checkpoints"
    phrases = best_phrases(a) if a.family == "text" else None
    failed = []
    for n in names:
        if (ck / f"{n}.safetensors").exists():
            print(n, "exists, skipped")
            continue
        c = slider_config(n, cfg, phrases)
        if a.steps:
            c["steps"] = c["save_every"] = a.steps
        print("training", n, flush=True)
        try:
            (train_slider if a.family == "text" else train_image_slider).train(c, ck)
        except Exception as e:  # keep the other variants of the night
            failed.append(n)
            print(f"FAILED {n}: {type(e).__name__}: {e}", flush=True)
        torch.cuda.empty_cache()
    gen, e = Generator(a.out), cfg["new_slider_eval"]
    for n in names:
        if (ck / f"{n}.safetensors").exists():
            gen.slider(n, ck / f"{n}.safetensors", cfg["sliders"][n]["start"], e["mask"],
                       cfg["sliders"][n].get("scales", e["scales"]), a.seeds)
    del gen
    evaluate(a.out)
    if failed:
        raise SystemExit(f"failed sliders: {failed}")


def write_report(a, cfg, t, fname, title):
    lim = cfg["limits"]
    txt = (f"# {title}\n\n`sad` = mean recognition of the ViT and HSEmotion. `ok` = identity ≥ {lim['identity_cos_min']}, "
           f"|Δage| ≤ {lim['abs_d_age_max']} (both age models), skin ΔE ≤ {lim['skin_dE_max']}, no face ≤ "
           f"{lim['no_face_max']:.0%}.\n\n" + t.round(3).to_markdown(index=False) + "\n")
    (a.out / fname).write_text(txt, encoding="utf-8")
    print(txt)


def report(a, cfg):
    t = add_ok(table(a.out, 2000, 2000 + a.seeds - 1), cfg["limits"])
    write_report(a, cfg, t, "report.md", f"Sad search, validation seeds 2000-{2000 + a.seeds - 1}")
    known = {v["name"] for v in cfg["inference"] + cfg["inference2"]} | set(cfg["sliders"])
    s = t[t["name"].isin(known)]
    best = s[s["ok"]].drop_duplicates("name").head(3)
    if len(best) < 3:  # nothing (or little) meets all limits: also carry the strongest rows, clearly marked ok = False
        rest = s[~s["name"].isin(best["name"]) & (s["name"] != "old_A_s0")].sort_values("sad", ascending=False)
        best = pd.concat([best, rest.drop_duplicates("name").head(3 - len(best))])
    (a.out / "best.json").write_text(json.dumps(
        [dict(name=r["name"], scale=float(r["scale"]), ok=bool(r["ok"])) for _, r in best.iterrows()], indent=1), encoding="utf-8")
    print("best:", (a.out / "best.json").read_text())


def confirm(a, cfg):
    report(a, cfg)
    best = json.loads((a.out / "best.json").read_text())
    todo = best + [dict(name="old_A_s0", scale=2.0)]
    gen = Generator(a.out)
    gen.phrases({"sad": cfg["phrases"]["sad"]}, a.total)
    for b in todo:
        lora, start, mask = variant(a, cfg, b["name"])
        gen.slider(b["name"], lora, start, mask, [b["scale"]], a.total)
    del gen
    evaluate(a.out)
    lo, hi = 2000 + a.seeds, 2000 + a.total - 1
    t = add_ok(table(a.out, lo, hi), cfg["limits"])
    write_report(a, cfg, t, "confirm.md", f"Best sad sliders on validation seeds {lo}-{hi} (not used for the choice)")
    from .protocol import cells, load_protocol as lp

    cols = [("reference", None)] + [("prompt_sad", None)] + [(b["name"], float(b["scale"])) for b in todo]
    rows = [(c, s) for s in range(lo, min(lo + 2, hi + 1)) for c in cells(lp())]
    S = 192
    img = Image.new("RGB", (S * len(cols), S * len(rows)))
    for y, (c, s) in enumerate(rows):
        for x, (n, sc) in enumerate(cols):
            f = f"{c.gender}_{c.age}_" + ("neutral" if n == "reference" else "sad" if sc is None else f"s{sc}") + f"_seed{s}.png"
            img.paste(Image.open(a.out / "images" / n / f).convert("RGB").resize((S, S)), (x * S, y * S))
    img.save(a.out / "confirm_grid.jpg", quality=90)
    print("grid columns:", cols)


def final(a, cfg):
    """The winner on ALL validation seeds (rule fixed before round 2) → images of that one row on the test split."""
    t = add_ok(table(a.out, 2000, 2000 + a.total - 1), cfg["limits"])
    known = {v["name"] for v in cfg["inference"] + cfg["inference2"]} | set(cfg["sliders"])
    t = t[t["name"].isin(known) & (t["n"] >= 6 * a.total)]
    write_report(a, cfg, t, "finalists.md", f"Finalists on all {a.total} validation seeds")
    ok = t[t["ok"]]
    if ok.empty:
        raise SystemExit("no finalist meets the limits; no test run")
    w = ok.iloc[0]
    (a.out / "final.json").write_text(json.dumps(dict(name=w["name"], scale=float(w["scale"])), indent=1), encoding="utf-8")
    print("winner:", w["name"], w["scale"])
    lora, start, mask = variant(a, cfg, w["name"])
    gen = Generator(a.test_out)
    gen.load(lora)
    gen.G.run(gen.pipe, gen.protocol, a.test_out, "test", "slider", name=f"sad_{w['name']}", target="sad",
              scales=[float(w["scale"])], network=gen.net, limit_seeds=a.test_seeds,
              mask_fn=gen.mask_fn if mask else None, slider_start=start)
    del gen
    evaluate(a.test_out)
    r = add_ok(table(a.test_out), cfg["limits"])
    r = r[r["name"].isin([f"sad_{w['name']}", "prompt_sad", "new_sad_A", "image_sad"])]
    write_report(a, cfg, r, "test.md", "Sad on the test seeds")


def control(a, cfg):
    """Same wording, gate and mask as the chosen slider, without our loss → what does the loss add? (val: scale, test: once)"""
    from . import train_slider

    v, mask = cfg["control"], cfg["new_slider_eval"]["mask"]
    n, ref = v["name"], v["versus"]
    lora = a.out / "checkpoints" / f"{n}.safetensors"
    if not lora.exists():
        c = slider_config(n, cfg, best_phrases(a), v)
        if a.steps:
            c["steps"] = c["save_every"] = a.steps
        train_slider.train(c, lora.parent)
        torch.cuda.empty_cache()
    gen = Generator(a.out)
    gen.slider(n, lora, v["start"], mask, v["scales"], a.total)
    gen.slider(ref["name"], a.out / "checkpoints" / f"{ref['name']}.safetensors", v["start"], mask, [ref["scale"]], a.total)
    del gen
    evaluate(a.out)
    t = add_ok(table(a.out, 2000, 2000 + a.total - 1), cfg["limits"])
    t = t[(t["name"] == n) | ((t["name"] == ref["name"]) & (t["scale"] == str(ref["scale"])))]
    write_report(a, cfg, t, "control_val.md", f"Control without our loss, {a.total} validation seeds")
    goal = t.loc[t["name"] == ref["name"], "sad"].iloc[0]
    own = t[t["name"] == n]
    matched = float(own.loc[(own["sad"] - goal).abs().idxmin(), "scale"])
    scales = sorted({ref["scale"], matched})
    (a.out / "control.json").write_text(json.dumps(dict(name=n, matched_scale=matched, test_scales=scales), indent=1), encoding="utf-8")
    print("matched scale:", matched)
    # the chosen slider is drawn again here, so that both sliders come from the same GPU (images differ slightly between GPU types)
    again = f"sad_{ref['name']}_again"
    gen = Generator(a.test_out)
    for name, f, ss in ((f"sad_{n}", lora, scales), (again, lora.parent / f"{ref['name']}.safetensors", [ref["scale"]])):
        gen.load(f)
        gen.G.run(gen.pipe, gen.protocol, a.test_out, "test", "slider", name=name, target="sad", scales=ss, network=gen.net,
                  limit_seeds=a.test_seeds, mask_fn=gen.mask_fn if mask else None, slider_start=v["start"])
    del gen
    evaluate(a.test_out)
    r = add_ok(table(a.test_out), cfg["limits"])
    r = r[r["name"].isin([f"sad_{n}", again, f"sad_{ref['name']}", "prompt_sad"])]
    write_report(a, cfg, r, "control_test.md", "Control without our loss on the test seeds")


STAGES = dict(control=control, inference2=inference2, final=final, screen=screen, inference=inference, pairs=pairs, train=train, report=report, confirm=confirm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True, help="folder with image_sad.safetensors and new/")
    ap.add_argument("--family", choices=["text", "kdef", "synth"], help="train stage")
    ap.add_argument("--only", nargs="+", help="train stage: only these sliders")
    ap.add_argument("--seeds", type=int, default=SEARCH_SEEDS)
    ap.add_argument("--total", type=int, default=20, help="confirm stage: validation seeds in total")
    ap.add_argument("--steps", type=int, help="override training steps (smoke test)")
    ap.add_argument("--portraits", type=int, default=120, help="pairs stage: training portraits to try")
    ap.add_argument("--pairs", type=int, default=24, help="pairs stage: pairs to keep")
    ap.add_argument("--test-out", type=Path, help="final stage: folder with the test images")
    ap.add_argument("--test-seeds", type=int, help="final stage: only the first n test seeds (smoke test)")
    a = ap.parse_args()
    if a.stage in ("final", "control") and not a.test_out:
        ap.error(f"{a.stage} needs --test-out")
    if a.stage == "train" and not a.family:
        ap.error("train needs --family")
    a.out.mkdir(parents=True, exist_ok=True)
    STAGES[a.stage](a, load_cfg())


if __name__ == "__main__":
    main()
