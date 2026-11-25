"""Compare a frozen landmark transfer with its original slider on matched validation or test pairs."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from emoslider import metrics as M
from emoslider.evaluate_sad import load_hsemotion, predict_crop
from emoslider.protocol import cells, load_protocol, seeds
from emoslider.sad_transfer import load_landmarks, transfer


def read_pairs(root, split="validation"):
    with (root / "metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        meta = [r for r in csv.DictReader(f) if r["split"] == split]
    rows = [r for r in meta if r["name"] == "new_sad_A" and r["emotion"] == "sad" and
            float(r["scale"]) == 2 and not float(r["k"] or 0)]
    protocol = load_protocol()
    expected = {(c.age, c.gender, s) for c in cells(protocol) for s in seeds(protocol, split)}
    if {(int(r["age"]), r["gender"], int(r["seed"])) for r in rows} != expected or len(rows) != len(expected):
        raise ValueError(f"Expected one new_sad_A@2 image for every {split} subject.")
    refs = {(r["age"], r["gender"], r["seed"]): r["path"] for r in meta if r["method"] == "reference"}
    for row in rows:
        if refs.get((row["age"], row["gender"], row["seed"])) != row["ref_path"]:
            raise ValueError(f"Incorrect neutral reference for {row['path']}")
    return rows


def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def generate(root, dest, rows, weights, region):
    model = load_landmarks(weights)
    detected = {}
    dest.mkdir(exist_ok=True, parents=True)
    for row in rows:
        img, ok = transfer(model, rgb(root / row["ref_path"]), rgb(root / row["path"]), region)
        img.save(dest / Path(row["path"]).name)
        detected[row["path"]] = ok
    return detected


def score(root, dest, rows, transferred, hse=None):
    expr = M.HFClassifier("trpakov/vit-face-expression")
    face_id = M.FaceNet()
    parser = M.FaceParser()
    output = []
    for row in rows:
        imgs = [rgb(root / row["ref_path"]), rgb(root / row["path"]), rgb(dest / Path(row["path"]).name)]
        labels = parser.parse(imgs)
        colors = [M.mean_lab(im, parser.face_mask(lab)) for im, lab in zip(imgs, labels)]
        boxes = [M.face_box(im) for im in imgs]
        valid = [i for i, b in enumerate(boxes) if b is not None]
        faces = [imgs[i].crop(boxes[i]) for i in valid]
        embed = dict(zip(valid, face_id.embed(faces)))
        pred = dict(zip(valid, M.expression_scores(expr, faces)["expr_top1"])) if faces else {}
        second = {i: predict_crop(hse, face)[0] for i, face in zip(valid, faces)} if hse is not None else {}
        for i, method in enumerate(["reference", "new_sad_A", "transfer"]):
            output.append(dict(seed=row["seed"], age=row["age"], gender=row["gender"], method=method,
                               transfer_applied=transferred[row["path"]], detected=i in valid,
                               recognized=pred.get(i) == "sad",
                               identity=float(embed[0] @ embed[i]) if 0 in embed and i in embed else np.nan,
                               skin_dE=float(np.linalg.norm(colors[i] - colors[0]))))
            if hse is not None:
                output[-1]["hse_recognized"] = second.get(i) == "sad"
    with (dest / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    # Use common eligible subjects for identity; keep all images in recognition rates.
    counts = Counter((r["age"], r["gender"], r["seed"]) for r in output if np.isfinite(r["identity"]))
    for method in ["reference", "new_sad_A", "transfer"]:
        group = [r for r in output if r["method"] == method]
        ids = [r["identity"] for r in group if counts[r["age"], r["gender"], r["seed"]] == 3]
        print(method, "sad", sum(r["recognized"] for r in group), "/", len(group),
              "identity", np.mean(ids), "common pairs", len(ids),
              "skin_dE", np.nanmean([r["skin_dE"] for r in group]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ["out", "dest", "landmarks"]:
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--region", choices=["features", "inner_face"], default="features")
    ap.add_argument("--split", choices=["validation", "test"], default="validation")
    ap.add_argument("--hse-model", type=Path, help="optional independent expression scorer for the test split")
    args = ap.parse_args()
    if args.hse_model and args.split != "test":
        ap.error("The protocol reserves HSEmotion for the test split.")
    data = read_pairs(args.out, args.split)
    hse = load_hsemotion(args.hse_model) if args.hse_model else None
    transferred = generate(args.out, args.dest, data, args.landmarks, args.region)
    print("Transfer applied:", sum(transferred.values()), "/", len(data), flush=True)
    score(args.out, args.dest, data, transferred, hse)
