"""Tahap 1 (sudah dikerjakan, boleh dilewati): CNN belajar dari sekitar 110 ribu gambar EMNIST.

Hasilnya sudah tersedia di models/pretrained_emnist.pt. Untuk mengulang (sekitar 15-20 menit):
    python pretrain.py D:/Daily/emnist/gzip.zip
"""
import os
import sys

import numpy as np
import torch

from src.cnn import build_model, fit, to_index, to_tensor
from src.data import ROOT
from src.emnist import read_zip, to_64

if __name__ == "__main__":
    torch.manual_seed(0)
    images, names, train, _ = read_zip(sys.argv[1])
    train = np.concatenate(train)
    x = to_tensor([to_64(images[i]) for i in train])
    y = to_index(np.array([names[i].lower() for i in train]))
    print("Gambar EMNIST:", len(x), flush=True)
    model = fit(build_model(), x, y, torch.ones(len(x)), steps=5 * (len(x) // 256), lr=3e-3, log=True)
    torch.save(model.state_dict(), os.path.join(ROOT, "models", "pretrained_emnist.pt"))
