"""Score generated images and compare every image with its same-seed neutral reference.

  python -m emoslider.evaluate --out outputs/eval

Reads <out>/metadata.csv (written by generate.py) and writes
  per_image.csv   one row per image (cached: already scored images are skipped)
  paired.csv      one row per non-reference image, with deltas vs. its reference
  summary.csv     per method × scale × emotion × cell: mean Δage + 95% bootstrap CI, sign test, recognition, ...
  pooled.csv      same, pooled over the 6 cells
  table1.md       proposal-style Table I (mean Δ age bin per cell, * = CI > 0)

Not yet included (Stream A TODO): second age model (MiVOLO), second expression model (HSEmotion),
LibreFace AUs. Add them as extra scorers in score_group().
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest
from tqdm.auto import tqdm

from . import metrics as M

AGE_MODEL = "nateraw/vit-age-classifier"
EXPR_MODEL = "trpakov/vit-face-expression"
BW_SATURATION = 0.06


class Scorers:
    def __init__(self):
        self.age = M.HFClassifier(AGE_MODEL)
        self.expr = M.HFClassifier(EXPR_MODEL)
        self.facenet = M.FaceNet()
        self.parser = M.FaceParser()
        self.lpips = M.OutsideFaceLPIPS()


def score_group(sc: Scorers, out: Path, ref_row: pd.Series, rows: pd.DataFrame) -> list[dict]:
    """Score the reference and the given rows (all share the same reference)."""
    all_rows = [ref_row] + [r for _, r in rows.iterrows()]
    imgs = [Image.open(out / r["path"]).convert("RGB") for r in all_rows]
    boxes = [M.face_box(im) for im in imgs]
    has = [b is not None for b in boxes]
    crops = [im.crop(b) for im, b in zip(imgs, boxes) if b is not None]
    ages = [int(r["age"]) for r, h in zip(all_rows, has) if h]

    res = [dict(path=r["path"], face_detected=h) for r, h in zip(all_rows, has)]
    if crops:
        a = M.age_scores(sc.age, crops, ages)
        e = M.expression_scores(sc.expr, crops)
        emb = sc.facenet.embed(crops)
        j = 0
        ref_emb = emb[0] if has[0] else None
        for i, h in enumerate(has):
            if not h:
                continue
            for k, v in {**a, **e}.items():
                res[i][k] = v[j].item() if hasattr(v[j], "item") else v[j]
            if ref_emb is not None:
                res[i]["identity_cos"] = float(emb[j] @ ref_emb)
            j += 1

    labels = sc.parser.parse(imgs)
    face = [sc.parser.face_mask(l) for l in labels]
    hair = [sc.parser.hair_mask(l) for l in labels]
    ref_hair_lab = M.mean_lab(imgs[0], hair[0])
    ref_box = M.bbox_of(face[0])
    for i, im in enumerate(imgs):
        res[i]["saturation"] = M.saturation(im)
        res[i]["face_frac"] = float(face[i].mean())
        box = M.bbox_of(face[i])
        res[i]["face_center_shift"] = float(np.linalg.norm(box[:2] - ref_box[:2]) / im.width)
        res[i]["face_size_ratio"] = float(box[2] * box[3] / max(ref_box[2] * ref_box[3], 1.0))
        res[i]["hair_dE"] = float(np.linalg.norm(M.mean_lab(im, hair[i]) - ref_hair_lab))
        res[i]["lpips_outside_face"] = 0.0 if i == 0 else sc.lpips(im, imgs[0], ~(face[i] | face[0]))
    return res


def score_all(out: Path) -> pd.DataFrame:
    meta = pd.read_csv(out / "metadata.csv")
    cache_path = out / "per_image.csv"
    cache = pd.read_csv(cache_path) if cache_path.exists() else pd.DataFrame(columns=["path"])
    done = set(cache["path"])
    todo = meta[~meta["path"].isin(done)]
    if len(todo):
        sc = Scorers()
        refs = meta[meta["method"] == "reference"].set_index("path")
        new = []
        for ref_path, grp in tqdm(todo.groupby("ref_path"), desc="scoring"):
            ref_row = refs.loc[ref_path].copy()
            ref_row["path"] = ref_path
            rows = grp[grp["path"] != ref_path]
            res = score_group(sc, out, ref_row, rows)
            new += res if ref_path not in done else res[1:]
            done.add(ref_path)
        cache = pd.concat([cache, pd.DataFrame(new)], ignore_index=True).drop_duplicates("path", keep="last")
        cache.to_csv(cache_path, index=False)
    return meta.merge(cache, on="path", how="left")


_rng = np.random.default_rng(260)


def boot_ci(x, reps=2000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    m = _rng.choice(x, size=(reps, len(x)), replace=True).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def pair(df: pd.DataFrame) -> pd.DataFrame:
    ref = df[df["method"] == "reference"].set_index("path")
    p = df[df["method"] != "reference"].copy()
    r = ref.loc[p["ref_path"]].reset_index(drop=True)
    p = p.reset_index(drop=True)
    p["d_age_bin"] = p["age_bin_score"] - r["age_bin_score"]
    p["d_prob_older"] = p["age_prob_older"] - r["age_prob_older"]
    p["mode_older"] = p["age_mode_bin"] > r["age_mode_bin"]
    p["mode_younger"] = p["age_mode_bin"] < r["age_mode_bin"]
    p["target_prob"] = [row.get(f"expr_{e}", np.nan) for e, (_, row) in zip(p["emotion"], p.iterrows())]
    p["recognized"] = p["expr_top1"] == p["emotion"]
    p["bw_switch"] = (r["saturation"] >= BW_SATURATION) & (p["saturation"] < BW_SATURATION)
    valid = p["face_detected"].fillna(False).astype(bool) & r["face_detected"].fillna(False).astype(bool).values
    p.loc[~valid, ["d_age_bin", "d_prob_older", "target_prob"]] = np.nan
    return p


def summarize(p: pd.DataFrame, keys) -> pd.DataFrame:
    rows = []
    for k, g in p.groupby(keys, dropna=False, sort=True):
        lo, hi = boot_ci(g["d_age_bin"])
        older, younger = int(g["mode_older"].sum()), int(g["mode_younger"].sum())
        rows.append({
            **dict(zip(keys, k if isinstance(k, tuple) else (k,))),
            "n": len(g),
            "d_age_bin": g["d_age_bin"].mean(), "ci_lo": lo, "ci_hi": hi, "ci_above_0": lo > 0,
            "d_prob_older": g["d_prob_older"].mean(),
            "mode_older": older, "mode_younger": younger,
            "sign_test_p": binomtest(older, older + younger).pvalue if older + younger else np.nan,
            "recognized": g["recognized"].mean(), "target_prob": g["target_prob"].mean(),
            "identity_cos": g["identity_cos"].mean(), "lpips_outside_face": g["lpips_outside_face"].mean(),
            "bw_switch": g["bw_switch"].mean(), "hair_dE": g["hair_dE"].mean(),
            "face_center_shift": g["face_center_shift"].mean(),
        })
    return pd.DataFrame(rows)


def table1(summary: pd.DataFrame) -> str:
    s = summary.copy()
    s["row"] = s["name"] + np.where(s["scale"].notna() & (s["scale"].astype(str) != ""),
                                    " @" + s["scale"].astype(str), "")
    s["col"] = s["age"].astype(str) + s["gender"].str[0].str.upper().replace({"W": "W", "M": "M"})
    s["val"] = s["d_age_bin"].map(lambda v: f"{v:+.2f}") + np.where(s["ci_above_0"], "*", "")
    t = s.pivot_table(index="row", columns="col", values="val", aggfunc="first")
    rec = s.groupby("row")["recognized"].mean().map(lambda v: f"{v:.0%}")
    t["recognized"] = rec
    return t.to_markdown(disable_numparse=True)  # keep the "+" signs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    df = score_all(out)
    p = pair(df)
    p.to_csv(out / "paired.csv", index=False)
    keys = ["name", "scale", "emotion", "age", "gender"]
    p["scale"] = p["scale"].fillna("")
    s = summarize(p, keys)
    s.to_csv(out / "summary.csv", index=False)
    pooled = summarize(p, ["name", "scale", "emotion"])
    pooled.to_csv(out / "pooled.csv", index=False)
    (out / "table1.md").write_text(table1(s), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(pooled.round(3).to_string(index=False))
    print()
    print((out / "table1.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
