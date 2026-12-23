"""Tebak satu gambar: python predict.py --img path/ke/gambar.png"""
import argparse
import os

import numpy as np
import torch

from src.cnn import CLASSES, build_model, predict_proba, to_tensor
from src.data import ROOT
from src.preprocess import preprocess_array


def load_model():
    model = build_model()
    model.load_state_dict(torch.load(os.path.join(ROOT, "models", "cnn.pt"), map_location="cpu"))
    return model.eval()


def classify(model, gray):
    """Input: array grayscale. Output: tebakan, keyakinan (%), dua tebakan berikutnya, gambar bersih."""
    clean = preprocess_array(gray)
    proba = predict_proba(model, to_tensor([clean]))[0]
    top = np.argsort(-proba)[:3]
    return str(CLASSES[top[0]]), float(proba[top[0]] * 100), [str(c) for c in CLASSES[top[1:]]], clean


if __name__ == "__main__":
    import cv2
    parser = argparse.ArgumentParser()
    parser.add_argument("--img", required=True)
    path = parser.parse_args().img
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"Gambar tidak bisa dibaca: {path}")
    pred, conf, others, _ = classify(load_model(), img)
    print(f"Tebakan: {pred} ({conf:.1f}%), kemungkinan lain: {', '.join(others)}")
