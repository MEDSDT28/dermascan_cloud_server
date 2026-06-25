"""
DermaScan - serveur d'inference FastAPI (pipeline complet).

POST /predict (une photo) ->
  1) segmentation de la lesion (U-Net ONNX)
  2) trace du contour sur la photo (image annotee renvoyee en base64)
  3) recadrage automatique sur la lesion puis classification (ResNet50 ONNX)
  4) infos indicatives : surface (%), indicateurs ABCDE, recommandation

Fichiers requis : classifier.onnx, segmentor.onnx, deploy_config.json
"""
import io
import os
import json
import base64

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from scipy import ndimage
from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, "deploy_config.json"), encoding="utf-8"))

CLASSES = CFG["classes"]
LABEL_NAMES = CFG["label_names"]
MEAN = np.array(CFG["mean"], dtype=np.float32)
STD = np.array(CFG["std"], dtype=np.float32)
SIZE = int(CFG["img_size"])
TEMP = float(CFG["temperature"])
MEL_IDX = int(CFG["mel_index"])
MEL_THRESHOLD = float(CFG["mel_threshold"])
ABSTAIN_THRESHOLD = float(CFG["abstain_threshold"])
USE_TTA = bool(CFG.get("use_tta", True))
DOMAIN_NOTE = CFG.get("domain_note", "")

clf = ort.InferenceSession(os.path.join(HERE, "classifier.onnx"),
                           providers=["CPUExecutionProvider"])
CLF_IN = clf.get_inputs()[0].name

SEG_PATH = os.path.join(HERE, "segmentor.onnx")
HAS_SEG = os.path.exists(SEG_PATH)
if HAS_SEG:
    seg = ort.InferenceSession(SEG_PATH, providers=["CPUExecutionProvider"])
    SEG_IN = seg.get_inputs()[0].name

app = FastAPI(title="DermaScan API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


def normalize(pil_img):
    arr = (np.asarray(pil_img, dtype=np.float32) / 255.0 - MEAN) / STD
    return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def segment_mask(seg_in_img):
    logits = seg.run(None, {SEG_IN: normalize(seg_in_img)})[0]
    prob = 1.0 / (1.0 + np.exp(-logits[0, 0]))
    mask = prob > 0.5
    lbl, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(np.ones_like(lbl), lbl, index=range(1, n + 1))
        mask = lbl == (int(np.argmax(sizes)) + 1)
    return mask


def level(x):
    return "faible" if x < 0.33 else ("modere" if x < 0.66 else "eleve")


def abcde_indicators(mask, rgb_small):
    area = int(mask.sum())
    if area < 30:
        return None
    cy, cx = ndimage.center_of_mass(mask)
    cy, cx = int(cy), int(cx)
    left = int(mask[:, :cx].sum()); right = int(mask[:, cx:].sum())
    top = int(mask[:cy, :].sum()); bot = int(mask[cy:, :].sum())
    asym = min((abs(left - right) + abs(top - bot)) / area, 1.0)

    border = 0.0
    try:
        from scipy.spatial import ConvexHull
        pts = np.column_stack(np.where(mask))
        hull = ConvexHull(pts)
        solidity = area / float(hull.volume)
        border = float(min(max(1.0 - solidity, 0.0), 1.0))
    except Exception:
        border = 0.0

    px = rgb_small[mask]
    color = float(min(px.std(axis=0).mean() / 64.0, 1.0)) if len(px) else 0.0

    ys, xs = np.where(mask)
    diam_rel = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) / mask.shape[0] * 100.0

    return {
        "asymetrie": {"score": round(asym, 2), "niveau": level(asym)},
        "bordure": {"score": round(border, 2), "niveau": level(border)},
        "couleur": {"score": round(color, 2), "niveau": level(color)},
        "diametre_relatif_pct": round(float(diam_rel), 1),
        "note": ("Indicateurs ABCDE indicatifs (non diagnostiques). "
                 "D = diametre relatif a l'image (pas en mm). E (evolution) non evalue."),
    }


def classify(crop_img):
    w, h = crop_img.size
    s = min(w, h)
    crop_img = crop_img.crop(((w - s) // 2, (h - s) // 2,
                              (w - s) // 2 + s, (h - s) // 2 + s))
    arr = normalize(crop_img.resize((SIZE, SIZE), Image.BILINEAR))
    views = [arr]
    if USE_TTA:
        views += [arr[:, :, :, ::-1], arr[:, :, ::-1, :], arr[:, :, ::-1, ::-1]]
    probs = [softmax(clf.run(None, {CLF_IN: np.ascontiguousarray(v)})[0] / TEMP)
             for v in views]
    return np.mean(probs, axis=0)[0]


def decision_from(probs):
    if probs[MEL_IDX] >= MEL_THRESHOLD:
        return MEL_IDX, "Suspicion de melanome", False
    idx = int(np.argmax(probs))
    if float(probs[idx]) < ABSTAIN_THRESHOLD:
        return idx, "Resultat incertain", True
    return idx, LABEL_NAMES[CLASSES[idx]], False


def recommandation(suspicion, abstain):
    if suspicion:
        return "Consultez rapidement un dermatologue."
    if abstain:
        return "Resultat incertain : un avis dermatologique est conseille."
    return ("Surveillez la lesion ; consultez en cas de changement de taille, "
            "couleur, forme ou en cas de saignement.")


def draw_contour(disp, mask_small):
    mask_disp = np.asarray(
        Image.fromarray((mask_small * 255).astype(np.uint8)).resize(disp.size, Image.NEAREST)
    ) > 127
    edge = mask_disp ^ ndimage.binary_erosion(mask_disp, iterations=1)
    edge = ndimage.binary_dilation(edge, iterations=2)
    out = np.asarray(disp).copy()
    out[edge] = [255, 40, 40]
    return Image.fromarray(out)


def to_b64(pil_img, quality=85):
    buf = io.BytesIO()
    pil_img.save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok", "segmentation": HAS_SEG, "classes": CLASSES}


@app.post("/predict")
async def predict(file: UploadFile = File(...), authorization: str = Header(default=None)):
    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Le fichier doit etre une image.")
    raw = await file.read()
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Image illisible.")

    disp = img
    if max(disp.size) > 720:
        r = 720 / max(disp.size)
        disp = disp.resize((int(disp.size[0] * r), int(disp.size[1] * r)), Image.BILINEAR)

    lesion_found = False
    surface_pct = None
    abcde = None
    annotated = disp
    crop = disp

    if HAS_SEG:
        seg_in = disp.resize((SIZE, SIZE), Image.BILINEAR)
        mask_s = segment_mask(seg_in)
        if mask_s.sum() > 30:
            lesion_found = True
            surface_pct = round(float(mask_s.sum()) / mask_s.size * 100.0, 1)
            abcde = abcde_indicators(mask_s, np.asarray(seg_in))
            annotated = draw_contour(disp, mask_s)
            ys, xs = np.where(mask_s)
            fx, fy = disp.size[0] / SIZE, disp.size[1] / SIZE
            x0, x1 = xs.min() * fx, xs.max() * fx
            y0, y1 = ys.min() * fy, ys.max() * fy
            mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
            box = (max(0, int(x0 - mx)), max(0, int(y0 - my)),
                   min(disp.size[0], int(x1 + mx)), min(disp.size[1], int(y1 + my)))
            crop = disp.crop(box)

    probs = classify(crop)
    idx, dec, abstain = decision_from(probs)
    suspicion = bool(probs[MEL_IDX] >= MEL_THRESHOLD)

    return {
        "classe_predite": CLASSES[idx],
        "nom": LABEL_NAMES[CLASSES[idx]],
        "confiance": round(float(probs[idx]), 4),
        "decision": dec,
        "abstention": abstain,
        "suspicion_melanome": suspicion,
        "probabilites": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
        "lesion_trouvee": lesion_found,
        "surface_pct": surface_pct,
        "abcde": abcde,
        "recommandation": recommandation(suspicion, abstain),
        "image_annotee": to_b64(annotated),
        "avertissement": DOMAIN_NOTE,
    }
