"""Independent HSEmotion evaluation of the three published sadness test conditions."""
from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .metrics import face_box
from .protocol import cells, load_protocol, seeds


CONDITIONS = {"reference": ("neutral", 0.0), "prompt_sad": ("sad", None),
              "image_sad": ("sad", 1.5), "new_sad_A": ("sad", 2.0)}
LABELS = ("angry", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise")
MODEL_SHA256 = "fa07e841fd06c7a67ee651ea4e6e4a3a2bb5695f47b37a7da50492526f59c898"


def test_rows(out):
    protocol = load_protocol()
    subjects = {(c.age, c.gender, s) for c in cells(protocol) for s in seeds(protocol, "test")}
    groups = {name: {} for name in CONDITIONS}
    with (out / "metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row["name"]
            if name not in groups or row["split"] != "test" or float(row["k"] or 0) != 0:
                continue
            condition = (row["emotion"], float(row["scale"]) if row["scale"] else None)
            if condition != CONDITIONS[name]:
                continue
            key = (int(row["age"]), row["gender"], int(row["seed"]))
            if key in groups[name]:
                raise ValueError(f"Duplicate test portrait for {name} {key}")
            groups[name][key] = row
    for name, group in groups.items():
        if set(group) != subjects:
            raise ValueError(f"{name}: expected the frozen test subjects, found {len(group)} rows")
        for key, row in group.items():
            if row["ref_path"] != groups["reference"][key]["path"]:
                raise ValueError(f"Incorrect neutral reference for {row['path']}")
            if not (out / row["path"]).is_file():
                raise FileNotFoundError(out / row["path"])
    return groups


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def predict(net, image):
    box = face_box(image)
    if box is None:
        return "", None
    return predict_crop(net, image.crop(box))


def predict_crop(net, face):
    # Official enet_b0_8_best_vgaf preprocessing on an RGB face crop.
    rgb = cv2.resize(np.asarray(face), (224, 224)).astype(np.float32) / 255
    rgb -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    rgb /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    net.setInput(rgb.transpose(2, 0, 1)[None])
    logits = net.forward().reshape(len(LABELS))
    probs = np.exp(logits - logits.max())
    return LABELS[int(logits.argmax())], float(probs[LABELS.index("sad")] / probs.sum())


def summarize(rows):
    n_sad = sum(r["hse_top1"] == "sad" for r in rows)
    return dict(n=len(rows), detected=sum(bool(r["hse_top1"]) for r in rows),
                n_sad=n_sad, sad_rate=n_sad / len(rows))


def load_hsemotion(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("Expected the official enet_b0_8_best_vgaf ONNX weights (see README).")
    return cv2.dnn.readNetFromONNX(str(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path, help="test_colab containing images and metadata.csv")
    ap.add_argument("--model", type=Path, default=Path("checkpoints/enet_b0_8_best_vgaf.onnx"))
    args = ap.parse_args()
    groups = test_rows(args.out)
    net = load_hsemotion(args.model)
    scores, summary = [], []
    for name, subjects in groups.items():
        by_cell = defaultdict(list)
        method_rows = []
        for (age, gender, seed), row in sorted(subjects.items()):
            with Image.open(args.out / row["path"]) as im:
                label, prob = predict(net, im.convert("RGB"))
            result = dict(name=name, scale=row["scale"], age=age, gender=gender, seed=seed,
                          path=row["path"], hse_top1=label, hse_p_sad=prob)
            method_rows.append(result)
            by_cell[age, gender].append(result)
        scores.extend(method_rows)
        pooled = summarize(method_rows)
        print(name, pooled, flush=True)
        summary.append(dict(name=name, age="all", gender="all", **pooled))
        for (age, gender), rows in by_cell.items():
            summary.append(dict(name=name, age=age, gender=gender, **summarize(rows)))
    write_csv(args.out / "hsemotion_sad_images.csv", scores)
    write_csv(args.out / "hsemotion_sad_summary.csv", summary)


if __name__ == "__main__":
    main()
