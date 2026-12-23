"""Model CNN, augmentasi, dan fungsi latih/tebak."""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = np.array(list("0123456789abcdefghijklmnopqrstuvwxyz"))


def block(c_in, c_out):
    """Dua lapis konvolusi (mencari pola garis dan lengkung), lalu gambar diperkecil 2x."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d(2))


def build_model():
    return nn.Sequential(                       # masuk: 1 x 32 x 32
        block(1, 24), block(24, 48), block(48, 96),  # keluar: 96 x 4 x 4
        nn.Flatten(), nn.Dropout(0.3),
        nn.Linear(96 * 16, 128), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(128, len(CLASSES)))


def to_tensor(images):
    """Hasil preprocessing 64x64 (0-1) menjadi tensor n x 1 x 32 x 32."""
    small = [cv2.resize(i, (32, 32), interpolation=cv2.INTER_AREA) for i in images]
    return torch.tensor(np.array(small, dtype=np.float32))[:, None]


def to_index(labels):
    return torch.tensor(np.searchsorted(CLASSES, labels))


def augment(x):
    """Variasi acak untuk data latih: putar, miring, besar-kecil, geser, tebal-tipis."""
    n = len(x)
    angle = (torch.rand(n) - 0.5) * 0.5
    scale = 1 + (torch.rand(n) - 0.5) * 0.3
    shear = (torch.rand(n) - 0.5) * 0.4
    shift = (torch.rand(n, 2) - 0.5) * 0.2
    row1 = torch.stack([scale * angle.cos(), -scale * angle.sin() + shear, shift[:, 0]], 1)
    row2 = torch.stack([scale * angle.sin(), scale * angle.cos(), shift[:, 1]], 1)
    grid = F.affine_grid(torch.stack([row1, row2], 1), x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)

    r = torch.rand(n)
    thick, thin = r < 0.2, r > 0.85
    x[thick] = F.max_pool2d(x[thick], 3, 1, 1) * 0.8 + x[thick] * 0.2
    x[thin] = -F.max_pool2d(-x[thin], 2, 1, 1)[:, :, :32, :32]
    return x


def fit(model, x, y, weights, steps, lr, batch=256, log=False):
    """weights menentukan seberapa sering tiap gambar terambil."""
    optimizer = torch.optim.AdamW(model.parameters(), lr, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps + 1)
    model.train()
    for step in range(1, steps + 1):
        i = torch.multinomial(weights, batch, replacement=True)
        loss = F.cross_entropy(model(augment(x[i])), y[i], label_smoothing=0.05)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if log and step % 100 == 0:
            print(f"  langkah {step}/{steps}, loss {loss.item():.3f}", flush=True)
    return model.eval()


@torch.no_grad()
def predict_proba(model, x):
    model.eval()
    return torch.cat([model(b).softmax(1) for b in x.split(512)]).numpy()
