"""Side-by-side grid from an evaluate.py output folder (rows = subjects, columns = method@scale).

  python tools/make_grid.py --out-dir VAL_DIR --cols reference new_sad_A@1.5 new_sad_A@2 image_sad@1.5 \
      --seed 2003 --png grid.png [--size 192]

Each row is one (gender, age) at the given seed; every image comes from the same seed as its reference.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cols", nargs="+", required=True, help="reference, prompt_sad, or NAME@SCALE")
    ap.add_argument("--seed", type=int, nargs="+", default=[2003])
    ap.add_argument("--ages", nargs="+", default=["25", "45", "65"])
    ap.add_argument("--genders", nargs="+", default=["woman", "man"])
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--png", required=True)
    a = ap.parse_args()
    img_dir = Path(a.out_dir) / "images"
    rows = [(g, age, s) for s in a.seed for g in a.genders for age in a.ages]
    S, H = a.size, 22
    grid = Image.new("RGB", (S * len(a.cols), H + S * len(rows)), "white")
    d = ImageDraw.Draw(grid)
    for j, col in enumerate(a.cols):
        d.text((j * S + 4, 4), col, fill="black")
        for i, (g, age, seed) in enumerate(rows):
            if col == "reference":
                p = img_dir / "reference" / f"{g}_{age}_neutral_seed{seed}.png"
            elif "@" in col:
                name, sc = col.split("@")
                p = img_dir / name / f"{g}_{age}_s{float(sc):.1f}_seed{seed}.png"
            else:  # prompt_<emotion>
                p = img_dir / col / f"{g}_{age}_{col.split('_', 1)[1]}_seed{seed}.png"
            if p.exists():
                grid.paste(Image.open(p).convert("RGB").resize((S, S)), (j * S, H + i * S))
            else:
                d.text((j * S + 4, H + i * S + S // 2), "missing", fill="red")
    grid.save(a.png)
    print("saved", a.png, grid.size)


if __name__ == "__main__":
    main()
