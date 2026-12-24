"""Human study (D11): images and questions for the Google Form, and the analysis of its answers.

  python -m emoslider.human_study prepare --out $P/test_colab --dest $P/human_study --key KEY.csv
  python -m emoslider.human_study analyze --answers answers.csv --key KEY.csv [--dest DIR]
  python -m emoslider.human_study power

One link, six short versions (chosen by birth month, so nobody picks a version). Each version has 15 items:
  8 pairs    same seed, plain Concept Slider + g·M vs. ours at matched expression strength → who looks older? (4 angry, 4 sad)
  6 singles  prompt / Concept Slider + g·M / ours, angry and sad → which expression?
  1 check    neutral 25-year-old vs. neutral 65-year-old → who looks older? (raters who miss it are excluded)
Faces are drawn at random from the test seeds; nobody sees the same face twice. All rules below were fixed before any answer.
"""
from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

VERSIONS = 6
METHODS = {  # emotion → {method: (image folder, scale)}; the two sliders have about the same recognition on the test set
    "angry": {"prompt": ("prompt_angry", None), "plain": ("vanilla_angry_g5M", 2.0), "ours": ("new_angry_gM", 2.0)},
    "sad": {"prompt": ("prompt_sad", None), "plain": ("sad_c_plain", 1.5), "ours": ("sad_text_p1_again", 2.25)},
}
Q_AGE = "Hangi fotoğraftaki kişi daha yaşlı görünüyor?"
Q_EXPR = "Bu yüzde hangi ifadeyi görüyorsunuz?"
C_AGE = ["A", "B"]  # forced choice: the pairs are very similar, "same" would hide small differences (a pure guess gives 50%)
C_EXPR = ["Nötr (ifadesiz)", "Mutlu", "Üzgün", "Kızgın", "Diğer"]
SKIP_SEEDS = {1017}  # the picture is split and shows two people, in every method
TARGET = {"angry": "Kızgın", "sad": "Üzgün"}


def pair_image(a, b, size=512, gap=24, top=56):
    im = Image.new("RGB", (2 * size + gap, size + top), "white")
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=40)
    for i, (p, letter) in enumerate(((a, "A"), (b, "B"))):
        im.paste(p.resize((size, size)), (i * (size + gap), top))
        d.text((i * (size + gap) + size // 2, top // 2), letter, fill="black", font=font, anchor="mm")
    return im


def prepare(out: Path, dest: Path, key_file: Path):
    d = pd.read_csv(out / "per_image.csv", low_memory=False).merge(pd.read_csv(out / "metadata.csv", low_memory=False), on="path")
    d = d[d["split"] == "test"]
    face = d["face_detected"].astype(str).eq("True")

    def rows(name, scale):
        m = d["name"].eq(name) & (d["scale"].eq(scale) if scale else True)
        return {(r.age, r.gender, r.seed): (r.path, ok) for r, ok in zip(d[m].itertuples(), face[m])}

    img = {(e, m): rows(*v) for e, ms in METHODS.items() for m, v in ms.items()}
    ref = rows("reference", None)
    cells = sorted({k[:2] for k in ref})
    rng = random.Random(485)
    pool = {}
    for c in cells:  # only faces that can be judged: a face is detected in the neutral image and in every method
        s = sorted(k for k in ref if k[:2] == c and k[2] not in SKIP_SEEDS and ref[k][1] and all(t[k][1] for t in img.values()))
        rng.shuffle(s)
        pool[c] = s
    print("usable faces per cell:", {f"{g} {a}": len(s) for (a, g), s in pool.items()})
    items = [[] for _ in range(VERSIONS)]
    for e in METHODS:
        faces = [pool[c].pop() for _ in range(4) for c in cells]  # 24 pairs: 4 per age/gender cell
        for i, f in enumerate(faces):  # round r, cell j → version (j + r): 4 different cells per version
            items[(i % 6 + i // 6) % VERSIONS].append(dict(task="age", emotion=e, method="ours_vs_plain", face=f))
        for j, c in enumerate(cells):  # 6 faces × 3 methods, every version sees a face at most once
            f = pool[c].pop()
            for k, m in enumerate(("prompt", "plain", "ours")):
                items[(j + 2 * k + (e == "sad")) % VERSIONS].append(dict(task="expression", emotion=e, method=m, face=f))
    for v in range(VERSIONS):
        g = ("woman", "man")[v % 2]
        items[v].append(dict(task="check", emotion="", method="", face=pool[(25, g)].pop(), old=pool[(65, g)].pop()))

    (dest / "images").mkdir(parents=True, exist_ok=False)
    key, form = [], []
    need = set()
    for i in (i for its in items for i in its):
        if i["task"] == "check":
            need |= {ref[i["face"]][0], ref[i["old"]][0]}
        else:
            need |= {img[i["emotion"], m][i["face"]][0] for m in (("ours", "plain") if i["task"] == "age" else (i["method"],))}
    with ThreadPoolExecutor(12) as pool_:  # Drive is slow one file at a time
        cache = dict(zip(sorted(need), pool_.map(lambda p: Image.open(out / p).convert("RGB"), sorted(need))))
    load = cache.__getitem__
    for v, its in enumerate(items, 1):
        assert len(its) == 15 and len({i["face"] for i in its}) == 15
        for e in METHODS:  # ours is A in half of the pairs of each emotion
            left = [True, True, False, False]
            rng.shuffle(left)
            for i, x in zip((i for i in its if i["task"] == "age" and i["emotion"] == e), left):
                i["ours_left"] = x
        rng.shuffle(its)
        qs = []
        for n, i in enumerate(its, 1):
            code, f = f"{v}{n:02}", i["face"]
            r = dict(code=code, version=v, task=i["task"], emotion=i["emotion"], method=i["method"], age=f[0], gender=f[1], seed=f[2])
            if i["task"] == "age":
                a, b = (load(img[i["emotion"], m][f][0]) for m in ("ours", "plain"))
                im = pair_image(a, b) if i["ours_left"] else pair_image(b, a)
                r["plain_side"] = "B" if i["ours_left"] else "A"
            elif i["task"] == "check":
                old_left = rng.random() < 0.5
                a, b = load(ref[f][0]), load(ref[i["old"]][0])
                im = pair_image(b, a) if old_left else pair_image(a, b)
                r["old_side"] = "A" if old_left else "B"
            else:
                im = load(img[i["emotion"], i["method"]][f][0])
            im.save(dest / "images" / f"{code}.jpg", quality=92)
            key.append(r)
            single = i["task"] == "expression"
            qs.append(dict(code=code, question=Q_EXPR if single else Q_AGE, choices=C_EXPR if single else C_AGE))
        form.append(qs)
    (dest / "form.json").write_text(json.dumps(form, ensure_ascii=False, indent=1), encoding="utf-8")
    key_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(key).to_csv(key_file, index=False)
    print(len(key), "images →", dest)


def boot(t, value, rng, n=4000):
    """Mean with a 95% CI that resamples raters and faces (both are random samples)."""
    m = t.pivot_table(index="rater", columns="code", values=value, aggfunc="mean").to_numpy(float)
    out = []
    for _ in range(n):
        x = m[rng.integers(0, m.shape[0], m.shape[0])][:, rng.integers(0, m.shape[1], m.shape[1])]
        if not np.isnan(x).all():
            out.append(np.nanmean(x))
    return float(np.nanmean(m)), *np.percentile(out, [2.5, 97.5])


def analyze(answers: Path, key_file: Path, dest: Path | None = None):
    a, key = pd.read_csv(answers, dtype=str), pd.read_csv(key_file, dtype={"code": str}).set_index("code")
    long = []
    for col in a.columns:  # question titles are "101. ..."; pandas/Forms may add nothing else
        code = col.split(".")[0].strip()
        if code in key.index:
            s = a[col].dropna()
            s = s[s.str.strip() != ""]
            long += [dict(rater=i, code=code, answer=x.strip()) for i, x in s.items()]
    t = pd.DataFrame(long).join(key, on="code")
    chk = t[t["task"] == "check"]
    good = set(chk[chk["answer"] == chk["old_side"]]["rater"])
    n_all = t["rater"].nunique()
    t = t[t["rater"].isin(good)]
    lines = [f"Raters: {n_all}, excluded by the check question: {n_all - len(good)}, used: {len(good)}",
             "Raters per version: " + ", ".join(f"{v}: {n}" for v, n in t.groupby("version")["rater"].nunique().items()), ""]
    rng = np.random.default_rng(0)
    age = t[t["task"] == "age"].copy()
    age["plain_older"] = (age["answer"] == age["plain_side"]).astype(float)
    lines += ["## Who looks older? (same face, plain Concept Slider + g·M vs. ours)", "",
              "Score = how often the plain slider's picture is chosen as older; above 50% means ours looks younger.", "",
              "| emotion | answers | plain slider older [95% CI] |", "|---|---:|---:|"]
    for e, x in [("both", age), *age.groupby("emotion")]:
        m, lo, hi = boot(x, "plain_older", rng)
        lines.append(f"| {e} | {len(x)} | {m:.0%} [{lo:.0%}, {hi:.0%}] |")
    ex = t[t["task"] == "expression"].copy()
    ex["hit"] = (ex["answer"] == ex["emotion"].map(TARGET)).astype(float)
    lines += ["", "## Which expression?", "", "| emotion | method | answers | recognized [95% CI] | most common answers |", "|---|---|---:|---:|---|"]
    for (e, m_), x in ex.groupby(["emotion", "method"]):
        m, lo, hi = boot(x, "hit", rng)
        top = ", ".join(f"{k} {v:.0%}" for k, v in x["answer"].value_counts(normalize=True).head(3).items())
        lines.append(f"| {e} | {m_} | {len(x)} | {m:.0%} [{lo:.0%}, {hi:.0%}] | {top} |")
    txt = "\n".join(lines) + "\n"
    print(txt)
    if dest:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "results.md").write_text("# Human study\n\n" + txt, encoding="utf-8")
        t.drop(columns=["rater"]).assign(rater=t["rater"].rank(method="dense").astype(int)).to_csv(dest / "answers_long.csv", index=False)
    return t


def power(n_sim=1500):
    """Chance to show 'ours looks younger' (95% CI above 50%) for N raters, for several true effects."""
    rng = np.random.default_rng(1)
    print("score  " + "  ".join(f"N={n:3d}" for n in (18, 30, 45, 60, 90, 120)))
    for p in (0.55, 0.60, 0.65, 0.70):
        row = []
        for n in (18, 30, 45, 60, 90, 120):
            face = np.clip(rng.normal(p, 0.18, (n_sim, 48)), 0, 1)  # faces differ in how much the plain slider ages them
            rater = rng.normal(0, 0.08, (n_sim, n))
            sets = np.arange(48).reshape(6, 8)[np.arange(n) % 6]
            pr = np.clip(face[:, sets] + rater[:, :, None], 0, 1)
            y = (rng.random(pr.shape) < pr).astype(float)
            fm = np.stack([y[:, np.arange(n) % 6 == v].mean(1) for v in range(6)], 1).reshape(n_sim, 48)
            se = np.sqrt(fm.var(1, ddof=1) / 48 + y.mean(2).var(1, ddof=1) / n)
            row.append(((fm.mean(1) - 1.96 * se) > 0.5).mean())
        print(f"{p:.0%}    " + "  ".join(f"{x:5.0%}" for x in row))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("prepare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--key", type=Path, required=True, help="which answer belongs to which method; do not share before the study ends")
    p = s.add_parser("analyze")
    p.add_argument("--answers", type=Path, required=True)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--dest", type=Path)
    s.add_parser("power")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.out, a.dest, a.key)
    elif a.cmd == "analyze":
        analyze(a.answers, a.key, a.dest)
    else:
        power()


if __name__ == "__main__":
    main()
