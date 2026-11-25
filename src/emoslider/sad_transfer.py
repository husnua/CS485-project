"""Transfer an existing sad slider's brow and mouth movements to its same-seed neutral portrait."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import Delaunay

from .metrics import face_box


def landmarks(model, image):
    box = face_box(image, pad_fraction=0)
    if box is None:
        return None
    x, y, right, bottom = box
    rect = np.array([[x, y, right - x, bottom - y]], dtype=np.int32)
    ok, points = model.fit(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY), rect)
    return points[0].reshape(68, 2) if ok else None


def expression_shape(neutral, sad):
    # Map the donor's eye line to the reference. Preserve the reference nose, jaw and eye corners.
    def frame(points):
        left, right = points[[36, 39]].mean(0), points[[42, 45]].mean(0)
        x, y = right - left
        return np.array([[x, y], [-y, x]]), (left + right) / 2

    base, origin = frame(neutral)
    donor, centre = frame(sad)
    aligned = (sad - centre) @ np.linalg.inv(donor) @ base + origin
    target = neutral.copy()
    target[17:27] = aligned[17:27]  # brows
    # Transfer the mouth shape relative to its own centre and width.
    mouth = aligned[48:68]
    mouth_width = np.linalg.norm(neutral[54] - neutral[48])
    donor_width = max(np.linalg.norm(mouth[6] - mouth[0]), 1)
    target[48:68] = neutral[48:68].mean(0) + (mouth - mouth.mean(0)) * mouth_width / donor_width
    max_shift = 0.18 * np.linalg.norm(base[0])
    delta = target - neutral
    return neutral + delta * np.minimum(1, max_shift / np.maximum(1, np.linalg.norm(delta, axis=1, keepdims=True)))


def warp_faces(images, shapes, target):
    h, w = images[0].shape[:2]
    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
    mesh = Delaunay(np.vstack([target, corners]))
    y, x = np.indices((h, w), dtype=np.float32)
    pixels = np.stack([x, y], axis=-1)
    index = mesh.find_simplex(pixels)
    transform = mesh.transform[index]
    weights = np.einsum("...ij,...j->...i", transform[..., :2, :], pixels - transform[..., 2, :])
    weights = np.dstack([weights, 1 - weights.sum(axis=2)])
    result = []
    for img, points in zip(images, shapes):
        vertices = np.vstack([points, corners])[mesh.simplices[index]]
        coords = np.einsum("...i,...ij->...j", weights, vertices).astype(np.float32)
        result.append(cv2.remap(img, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return result


def transfer(model, neutral, sad, region="features"):
    """Return the corrected RGB portrait and whether both sets of landmarks were found."""
    if neutral.size != sad.size:
        raise ValueError("The two renders must have the same dimensions.")
    ref, edit = landmarks(model, neutral), landmarks(model, sad)
    if ref is None or edit is None:
        return neutral.copy(), False
    target = expression_shape(ref, edit)
    raw = np.asarray(neutral)
    ref_img, sad_img = warp_faces([raw, np.asarray(sad)], [ref, edit], target)
    mask = np.zeros(raw.shape[:2], np.uint8)
    features = (np.r_[17:22, 36:42], np.r_[22:27, 42:48], np.r_[48:68])
    if region == "inner_face":
        features = (np.r_[2:15, 17:27],)
    elif region != "features":
        raise ValueError(f"Unknown expression transfer region: {region}")
    for indices in features:
        cv2.fillConvexPoly(mask, cv2.convexHull(target[indices].round().astype(np.int32)), 255)
    radius = max(2, round(float(np.linalg.norm(target[45] - target[36])) * 0.09))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    mask = cv2.GaussianBlur(cv2.dilate(mask, kernel), (0, 0), radius * 0.55).astype(np.float32) / 255
    ref_lab = cv2.cvtColor(ref_img, cv2.COLOR_RGB2LAB).astype(np.float32)
    donor_l = cv2.cvtColor(sad_img, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
    ref_l = ref_lab[:, :, 0]
    # Copy local expression detail; keep the reference chroma and broad lighting.
    residual = donor_l - ref_l
    if region == "inner_face":
        # Include cheek and forehead shading at a broader scale than isolated features.
        ref_lab[:, :, 0] += residual - cv2.GaussianBlur(residual, (0, 0), radius * 3.0)
    else:
        ref_lab[:, :, 0] += 0.7 * (residual - cv2.GaussianBlur(residual, (0, 0), radius * 1.7))
    face = cv2.cvtColor(np.clip(ref_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return Image.fromarray(np.rint(raw + mask[..., None] * (face.astype(np.float32) - raw)).astype(np.uint8)), True


def load_landmarks(path):
    if not hasattr(cv2, "face"):
        raise RuntimeError("The landmark experiment requires an OpenCV contrib build (see README).")
    model = cv2.face.createFacemarkLBF()
    model.loadModel(str(path))
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("neutral", "sad", "landmarks", "output"):
        ap.add_argument("--" + arg, type=Path, required=True)
    ap.add_argument("--region", choices=["features", "inner_face"], default="features")
    args = ap.parse_args()
    with Image.open(args.neutral) as ref, Image.open(args.sad) as edit:
        result, found = transfer(load_landmarks(args.landmarks), ref.convert("RGB"), edit.convert("RGB"), args.region)
    result.save(args.output)
    if not found:
        print("Face landmarks missing. Saved the neutral reference.")
