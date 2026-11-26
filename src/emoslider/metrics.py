"""Image metrics used by evaluate.py. All models here are TEST models (see configs/test_protocol.yaml),
except face parsing, which only builds masks.

Each scorer takes a list of PIL images and returns a dict of numpy arrays (one value per image).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- face crop (pilot: OpenCV Haar, 20% pad)
_haar = None


def face_box(img: Image.Image, pad_fraction: float = 0.20):
    """Largest Haar face, padded by 20% by default. Returns (x0,y0,x1,y1) or None."""
    global _haar
    if _haar is None:
        _haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    arr = np.asarray(img.convert("RGB"))
    cand = _haar.detectMultiScale(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), scaleFactor=1.06, minNeighbors=3,
                                  minSize=(30, 30))
    if len(cand) == 0:
        return None
    x, y, w, h = max(cand, key=lambda p: p[2] * p[3])
    pad = int(max(w, h) * pad_fraction)
    return (max(0, x - pad), max(0, y - pad), min(img.width, x + w + pad), min(img.height, y + h + pad))


# ---------------------------------------------------------------- HF image classifiers (age, expression)
class HFClassifier:
    def __init__(self, model_id: str):
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageClassification.from_pretrained(model_id, use_safetensors=True).to(DEVICE).eval()
        self.labels = [self.model.config.id2label[i].lower().strip() for i in range(self.model.config.num_labels)]

    @torch.inference_mode()
    def probs(self, faces: list[Image.Image], bs: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(faces), bs):
            inp = self.proc(images=faces[i:i + bs], return_tensors="pt").to(DEVICE)
            out.append(self.model(**inp).logits.softmax(-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.labels)))


AGE_BIN_OF_PROMPT = {25: "20-29", 45: "40-49", 65: "60-69"}  # nateraw/vit-age-classifier bins


def age_scores(clf: HFClassifier, faces, prompt_ages, prefix="age") -> dict:
    """Works for any classifier with the decade bins 0-2, 3-9, 10-19, …, 60-69, 70+ (ViT and FairFace share them)."""
    p = clf.probs(faces)
    idx = np.arange(len(clf.labels), dtype=float)
    tgt = np.array([clf.labels.index(AGE_BIN_OF_PROMPT[int(a)]) for a in prompt_ages])
    return {
        f"{prefix}_bin_score": p @ idx,  # expected bin index (pilot metric; +1 = one decade older)
        f"{prefix}_mode_bin": p.argmax(1),
        f"{prefix}_prob_older": np.array([pi[t + 1:].sum() for pi, t in zip(p, tgt)]),
    }


# ---------------------------------------------------------------- second expression model (HSEmotion, test-only; #2)
class HSEmotion:
    """HSEmotion EfficientNet-B0 trained on AffectNet (Savchenko 2022), ONNX build (`pip install hsemotion-onnx`).
    A different architecture and training set than the ViT/FER2013 expression model, so agreement is evidence."""
    NAMES = {"anger": "angry", "happiness": "happy", "sadness": "sad"}

    def __init__(self, model_name="enet_b0_8_best_vgaf"):
        from hsemotion_onnx.facial_emotions import HSEmotionRecognizer

        self.fer = HSEmotionRecognizer(model_name=model_name)
        n = len(self.fer.idx_to_class)
        self.labels = [self.NAMES.get(self.fer.idx_to_class[i].lower(), self.fer.idx_to_class[i].lower())
                       for i in range(n)]

    def probs(self, faces: list[Image.Image]) -> np.ndarray:
        if not faces:
            return np.zeros((0, len(self.labels)))
        _, scores = self.fer.predict_multi_emotions([np.asarray(f.convert("RGB")) for f in faces], logits=False)
        return np.asarray(scores, dtype=float)


def expression_scores(clf: HFClassifier, faces, prefix="expr") -> dict:
    p = clf.probs(faces)
    res = {f"{prefix}_{lab}": p[:, i] for i, lab in enumerate(clf.labels)}
    res[f"{prefix}_top1"] = np.array([clf.labels[i] for i in p.argmax(1)])
    return res


# ---------------------------------------------------------------- identity (FaceNet, test-only; D7)
class FaceNet:
    def __init__(self):
        from facenet_pytorch import InceptionResnetV1

        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)

    @torch.inference_mode()
    def embed(self, faces: list[Image.Image]) -> np.ndarray:
        if not faces:
            return np.zeros((0, 512))
        x = np.stack([np.asarray(f.convert("RGB").resize((160, 160)), dtype=np.float32) for f in faces])
        x = torch.from_numpy((x - 127.5) / 128.0).permute(0, 3, 1, 2).to(DEVICE)
        e = torch.nn.functional.normalize(self.model(x), dim=1)
        return e.cpu().numpy()


# ---------------------------------------------------------------- face parsing (masks for LPIPS / M; D10)
FACE_PARTS = {"skin", "nose", "eye_g", "l_eye", "r_eye", "l_brow", "r_brow", "l_ear", "r_ear", "mouth", "u_lip",
              "l_lip", "ear_r"}


class FaceParser:
    """SegFormer trained on CelebAMask-HQ (jonathandinu/face-parsing); same label set as the BiSeNet model."""

    def __init__(self, model_id="jonathandinu/face-parsing"):
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self.proc = SegformerImageProcessor.from_pretrained(model_id)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_id).to(DEVICE).eval()
        lab = {int(k): v for k, v in self.model.config.id2label.items()}
        self.face_ids = [i for i, n in lab.items() if n in FACE_PARTS]
        self.hair_id = next(i for i, n in lab.items() if n == "hair")

    @torch.inference_mode()
    def parse(self, imgs: list[Image.Image], bs: int = 8) -> np.ndarray:
        out = []
        for i in range(0, len(imgs), bs):
            batch = imgs[i:i + bs]
            inp = self.proc(images=batch, return_tensors="pt").to(DEVICE)
            logits = self.model(**inp).logits
            logits = torch.nn.functional.interpolate(logits, size=batch[0].size[::-1], mode="bilinear",
                                                     align_corners=False)
            out.append(logits.argmax(1).cpu().numpy().astype(np.uint8))
        return np.concatenate(out)

    def face_mask(self, labels: np.ndarray) -> np.ndarray:
        return np.isin(labels, self.face_ids)

    def hair_mask(self, labels: np.ndarray) -> np.ndarray:
        return labels == self.hair_id


def soft_face_mask(parser: FaceParser, imgs: list[Image.Image], dilate: int = 8, blur: int = 15) -> torch.Tensor:
    """Face mask M for the face-only slider (D10): face parts without hair, dilated, soft edge. (B,1,H,W) in [0,1]."""
    masks = []
    for m in parser.face_mask(parser.parse(imgs)):
        m = m.astype(np.uint8) * 255
        if dilate:
            m = cv2.dilate(m, np.ones((dilate, dilate), np.uint8))
        if blur:
            m = cv2.GaussianBlur(m, (blur | 1, blur | 1), 0)
        masks.append(torch.from_numpy(m.astype(np.float32) / 255.0))
    return torch.stack(masks)[:, None]


# ---------------------------------------------------------------- outside-face change (LPIPS)
class OutsideFaceLPIPS:
    def __init__(self):
        import lpips

        self.fn = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(DEVICE).eval()

    @torch.inference_mode()
    def __call__(self, img: Image.Image, ref: Image.Image, outside: np.ndarray) -> float:
        def t(im):
            x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 127.5 - 1.0)
            return x.permute(2, 0, 1)[None].to(DEVICE)

        d = self.fn(t(img), t(ref))[0, 0].cpu().numpy()
        if outside.shape != d.shape:
            outside = cv2.resize(outside.astype(np.uint8), d.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        return float(d[outside].mean()) if outside.any() else float("nan")


# ---------------------------------------------------------------- style checks
def saturation(img: Image.Image) -> float:
    """Mean HSV saturation in [0,1]; < ~0.06 means (near) black-and-white."""
    hsv = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2HSV)
    return float(hsv[..., 1].mean() / 255.0)


def mean_lab(img: Image.Image, mask: np.ndarray):
    lab = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab[mask].mean(0) if mask.sum() > 50 else np.full(3, np.nan)


def bbox_of(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.full(4, np.nan)
    return np.array([xs.mean(), ys.mean(), xs.max() - xs.min(), ys.max() - ys.min()], dtype=float)
