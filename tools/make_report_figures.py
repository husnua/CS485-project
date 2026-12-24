"""Figures and table bodies of the final report (docs/report/latex), made from the evaluation folders.

  python tools/make_report_figures.py --test $P/test_colab --val VAL_DIR --out docs/report/latex

The image grids use the first test seed (1000) for all six subjects, so no example is picked by hand.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

CELLS = [(25, "woman"), (45, "woman"), (65, "woman"), (25, "man"), (45, "man"), (65, "man")]
SEED = 1000
ANGRY = [("Neutral\n(reference)", "reference", None), ("Prompt\n“angry”", "prompt_angry", None), ("Concept\nSlider", "vanilla_angry", 1.5),
         ("Concept\nSlider + g·M", "vanilla_angry_g5M", 2.0), ("Ours", "new_angry_gM", 2.0)]
SAD = [("Neutral\n(reference)", "reference", None), ("Prompt\n“sad”", "prompt_sad", None), ("KDEF image\nslider", "image_sad", 1.5),
       ("Concept\nSlider + g·M", "sad_c_plain", 1.5), ("Ours", "sad_text_p1_again", 2.25)]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#7a7a7a"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8,
                     "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def sel(d, name, scale):
    return d[d["name"].eq(name) & (d["scale"].eq(scale) if scale else True)]


def grid(meta, root, rows, out):
    paths = [[root / sel(meta, n, s).set_index(["age", "gender", "seed"]).loc[(a, g, SEED), "path"] for a, g in CELLS] for _, n, s in rows]
    with ThreadPoolExecutor(12) as ex:
        ims = list(ex.map(lambda p: np.asarray(Image.open(p).convert("RGB").resize((320, 320), Image.LANCZOS)), sum(paths, [])))
    W, left, top, gap = 7.16, 0.68, 0.17, 0.03
    s = (W - left - 5 * gap) / 6
    H = top + len(rows) * s + (len(rows) - 1) * gap
    fig = plt.figure(figsize=(W, H))
    for r, (label, *_) in enumerate(rows):
        y = H - top - (r + 1) * s - r * gap
        fig.text((left - 0.06) / W, (y + s / 2) / H, label, ha="right", va="center", fontsize=8, weight="bold" if label == "Ours" else "normal")
        for c in range(6):
            ax = fig.add_axes([(left + c * (s + gap)) / W, y / H, s / W, s / H])
            ax.imshow(ims[r * 6 + c], interpolation="none")
            ax.axis("off")
            if r == 0:
                ax.set_title(f"{CELLS[c][1]}, {CELLS[c][0]}", fontsize=8, pad=2)
    fig.savefig(out, dpi=350, pil_kwargs={"quality": 90})
    plt.close(fig)


def tradeoff(p, out):
    """Age shift against recognition on the test set, one panel per emotion."""
    panels = [("Anger", [("Prompt", "prompt_angry", None, GRAY, "D", True, (6, -3), "left"), ("Concept Slider", "vanilla_angry", 1.5, ORANGE, "s", False, (-7, 6), "right"),
                         ("Concept Slider + $g{\\cdot}M$", "vanilla_angry_g5M", 2.0, ORANGE, "s", True, (0, 0), None), ("Ours", "new_angry_gM", 2.0, BLUE, "o", True, (-7, -3), "right")]),
              ("Sadness", [("Prompt", "prompt_sad", None, GRAY, "D", True, (6, -3), "left"),
                           ("Concept Slider + $g{\\cdot}M$", "sad_c_plain", 1.5, ORANGE, "s", True, (-7, 5), "right"),
                           ("Ours", "sad_text_p1_again", 2.25, BLUE, "o", True, (-7, -3), "right")])]
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.05), sharey=True, layout="constrained")
    handles = {}
    for ax, (title, ms) in zip(axs, panels):
        for label, n, s, col, mk, full, *_ in ms:
            r = sel(p, n, s).iloc[0]
            h = ax.errorbar(100 * r["recognized"], r["d_age_bin"], yerr=[[r["d_age_bin"] - r["ci_lo"]], [r["ci_hi"] - r["d_age_bin"]]], fmt=mk, ms=6,
                            mfc=col if full else "white", mec=col, mew=1.3, ecolor=col, elinewidth=1.2, capsize=0, zorder=3)
            handles.setdefault(label, h)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        ax.set_title(title, fontsize=8.5, color=INK, pad=3)
        ax.set_xlim(0, 75)
        ax.set_xticks([0, 25, 50, 75], ["0", "25", "50", "75"])
        ax.set_ylim(-0.05, 0.65)
        ax.set_yticks([0, 0.2, 0.4, 0.6])
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.supxlabel("Recognized by the ViT classifier (%)", fontsize=8, color=INK2)
    axs[0].set_ylabel("Δage (ViT, ten-year groups)", fontsize=8)
    fig.legend(handles.values(), handles.keys(), loc="outside upper center", ncols=2, frameon=False, fontsize=7.5, handletextpad=0.3, columnspacing=1.2)
    fig.savefig(out)
    plt.close(fig)


num = lambda v, n=2: f"{v:.{n}f}"
sgn = lambda v: f"${v:+.2f}$".replace("+-", "-").replace("$-0.00$", "$+0.00$")
ci = lambda r, m, lo, hi: f"{sgn(r[m])} [{r[lo]:.2f}, {r[hi]:.2f}]".replace("-0.00,", "0.00,").replace("[-", "[$-$").replace(", -", ", $-$")
pct = lambda v: f"{100 * v:.0f}"


def main_table(p, out):
    blocks = [("Anger", [("Prompt ``angry''", "prompt_angry", None), ("Masked prompt switching", "masked_mix5_angry", None), ("Concept Slider, scale 1.5", "vanilla_angry", 1.5),
                         None, ("Concept Slider + $g{\\cdot}M$, scale 2", "vanilla_angry_g5M", 2.0), ("\\textbf{Ours}, scale 2", "new_angry_gM", 2.0)]),
              ("Sadness", [("Prompt ``sad''", "prompt_sad", None), ("Masked prompt switching", "masked_mix5_sad", None), ("KDEF image slider, scale 1.5", "image_sad", 1.5),
                           ("KDEF image slider + our loss, scale 2", "new_sad_A", 2.0), None,
                           ("Concept Slider + $g{\\cdot}M$, scale 1.5", "sad_c_plain", 1.5), ("\\textbf{Ours}, scale 2.25", "sad_text_p1_again", 2.25)]),
              ("Happiness (anger settings, no tuning)", [("Prompt ``happy''", "prompt_happy", None), ("Concept Slider, scale 2", "vanilla_happy", 2.0), ("\\textbf{Ours}, scale 2", "new_happy_gM", 2.0)])]
    L = []
    for i, (title, rows) in enumerate(blocks):
        L.append(("\\midrule\n" if i else "") + f"\\multicolumn{{9}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for row in rows:
            if row is None:
                L.append("\\cmidrule(l{1em}){1-9}")
                continue
            r = sel(p, row[1], row[2]).iloc[0]
            L.append("\\quad " + " & ".join([row[0], pct(r["recognized"]), pct(r["recognized2"]), ci(r, "d_age_bin", "ci_lo", "ci_hi"), ci(r, "d_age2_bin", "ci2_lo", "ci2_hi"),
                                              num(r["identity_cos"]), num(r["lpips_outside_face"]), num(r["skin_dE"], 1), pct(r["bw_switch"])]) + " \\\\")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


def ablation_table(p, out):
    rows = [("Full method", "new_angry_gM"), ("no mask $M$", "new_angry_g"), ("no gate $g$", "new_angry_M"), ("no gate, no mask", "new_angry"), ("no attributes", "new_angry_gM_no_attr"),
            ("no action units", "new_angry_gM_no_au"), ("no identity", "new_angry_gM_no_id"), ("no background", "new_angry_gM_no_lpips"), ("no face color", "new_angry_gM_no_color"),
            ("vanilla training", "vanilla_angry_g5M")]
    L = []
    for label, n in rows:
        r = sel(p, n, 2.0).iloc[0]
        L.append(" & ".join([label, pct(r["recognized"]), ci(r, "d_age_bin", "ci_lo", "ci_hi"), num(r["identity_cos"]), num(r["lpips_outside_face"]), num(r["skin_dE"], 1)]) + " \\\\")
        if n == "new_angry_gM":
            L.append("\\midrule")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


def cell_table(s, out):
    L = []
    for i, (title, rows) in enumerate([("Anger", [("Prompt", "prompt_angry", None), ("CS + $g{\\cdot}M$", "vanilla_angry_g5M", 2.0), ("\\textbf{Ours}", "new_angry_gM", 2.0)]),
                                       ("Sadness", [("Prompt", "prompt_sad", None), ("CS + $g{\\cdot}M$", "sad_c_plain", 1.5), ("\\textbf{Ours}", "sad_text_p1_again", 2.25)])]):
        L.append(("\\midrule\n" if i else "") + f"\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for label, n, sc in rows:
            d = sel(s, n, sc).set_index(["age", "gender"])
            v = []
            for a, g in [(25, "woman"), (25, "man"), (45, "woman"), (45, "man"), (65, "woman"), (65, "man")]:
                r = d.loc[(a, g)]
                v.append(sgn(r["d_age_bin"]) + ("$^{*}$" if r["ci_lo"] > 0 else "$^{\\dagger}$" if r["ci_hi"] < 0 else ""))
            L.append("\\quad " + " & ".join([label] + v) + " \\\\")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


def gate_table(v, out):
    L = []
    for label, n in [("all 25 steps", "vanilla_angry"), ("all steps, mask $M$", "vanilla_angry_M"), ("after step 5", "vanilla_angry_g5"), ("after step 8", "vanilla_angry_g8"),
                     ("after step 5, mask $M$", "vanilla_angry_g5M")]:
        r = sel(v, n, 1.5).iloc[0]
        L.append(" & ".join([label, pct(r["recognized"]), sgn(r["d_age_bin"]), num(r["identity_cos"]), num(r["lpips_outside_face"]), num(r["skin_dE"], 1), pct(r["bw_switch"])]) + " \\\\")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


def effect_table(d, out, reps=10000):
    """Ours minus the plain slider on the same portraits; 95% intervals resample the 30 seeds."""
    rng = np.random.default_rng(0)
    L = []
    for title, a, b in [("Anger", ("new_angry_gM", 2.0), ("vanilla_angry_g5M", 2.0)), ("Sadness", ("sad_text_p1_again", 2.25), ("sad_c_plain", 1.5))]:
        A, B = (sel(d, *x).set_index(["age", "gender", "seed"]).sort_index() for x in (a, b))
        assert len(A) == len(B) == 180
        L.append(("\\midrule\n" if L else "") + f"\\multicolumn{{2}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for label, c, k, n in [("$\\Delta$age, ViT", "d_age_bin", 1, 2), ("$\\Delta$age, FairFace", "d_age2_bin", 1, 2), ("Recognized, ViT (points)", "recognized", 100, 1),
                               ("Recognized, HSEmotion (points)", "recognized2", 100, 1), ("Identity", "identity_cos", 1, 2), ("Skin $\\Delta E$", "skin_dE", 1, 1)]:
            m = (k * (A[c].astype(float) - B[c].astype(float))).unstack("seed").to_numpy()
            draws = rng.integers(0, 30, (reps, 30))
            bs = np.nanmean(m[:, draws], axis=(0, 2))
            f = lambda x: f"${x:+.{n}f}$"
            L.append(f"\\quad {label} & {f(np.nanmean(m))} [{f(np.percentile(bs, 2.5))}, {f(np.percentile(bs, 97.5))}] \\\\")
            if c == "d_age_bin":
                # Compare magnitudes per portrait with the same seed draws as signed age.
                change = (A[c].abs() - B[c].abs()).unstack("seed").to_numpy()
                lo, hi = np.percentile(np.nanmean(change[:, draws], axis=(0, 2)), [2.5, 97.5])
                L.append(f"\\quad Absolute $\\Delta$age, ViT & {f(np.nanmean(change))} [{f(lo)}, {f(hi)}] \\\\")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


def diagram_images(meta, root, out):
    from emoslider import metrics as M

    get = lambda n, s: Image.open(root / sel(meta, n, s).set_index(["age", "gender", "seed"]).loc[(45, "woman", SEED), "path"]).convert("RGB")
    ref = get("reference", None)
    ref.resize((256, 256), Image.LANCZOS).save(out / "diag_neutral.jpg", quality=92)
    get("new_angry_gM", 2.0).resize((256, 256), Image.LANCZOS).save(out / "diag_ours.jpg", quality=92)
    m = M.soft_face_mask(M.FaceParser(), [ref])[0, 0].numpy()
    Image.fromarray((m * 255).astype(np.uint8)).resize((256, 256), Image.LANCZOS).save(out / "diag_mask.jpg", quality=92)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=Path, required=True, help="evaluated test folder (images + csv)")
    ap.add_argument("--val", type=Path, required=True, help="evaluated validation folder with the gate comparison")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    fig, tab = a.out / "figures", a.out / "tables"
    fig.mkdir(parents=True, exist_ok=True)
    tab.mkdir(parents=True, exist_ok=True)
    read = lambda f: pd.read_csv(a.test / f, low_memory=False)
    meta, pooled, paired = read("metadata.csv").drop_duplicates("path"), read("pooled.csv"), read("paired.csv")
    grid(meta, a.test, ANGRY, fig / "grid_angry.jpg")
    grid(meta, a.test, SAD, fig / "grid_sad.jpg")
    tradeoff(pooled, fig / "tradeoff.pdf")
    main_table(pooled, tab / "main.tex")
    ablation_table(pooled, tab / "ablation.tex")
    cell_table(read("summary.csv"), tab / "cells.tex")
    gate_table(pd.read_csv(a.val / "pooled.csv"), tab / "gate.tex")
    effect_table(paired, tab / "effect.tex")
    diagram_images(meta, a.test, fig)


if __name__ == "__main__":
    main()
