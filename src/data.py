"""Membaca 901 foto unik milik sendiri."""
import csv
import os

import numpy as np

from src.preprocess import preprocess_img

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_own():
    with open(os.path.join(ROOT, "dataset", "originals.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    images = [preprocess_img(os.path.join(ROOT, *r["file_name"].split("/"))) for r in rows]
    missing = [r["file_name"] for r, img in zip(rows, images) if img is None]
    if missing:
        raise SystemExit(f"{len(missing)} foto tidak ditemukan, contoh: {missing[0]}")
    return images, np.array([r["label"] for r in rows])
