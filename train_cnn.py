"""Tahap 2: lanjutkan latihan CNN dengan foto sendiri (fine-tuning), lalu evaluasi.

Evaluasi 5-fold pada 901 foto unik: tiap foto ditebak oleh model yang belum pernah melihatnya.
Tulisan orang lain diukur dengan gambar uji EMNIST yang tidak pernah ikut dilatih.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from src.cnn import CLASSES, build_model, fit, predict_proba, to_index, to_tensor
from src.data import ROOT, load_own
from src.emnist import load_emnist

STEPS = 156


def fine_tune(own_x, own_y, emnist_x, emnist_y):
    """Mulai dari model EMNIST. Tiap batch kira-kira separuh foto sendiri, separuh EMNIST."""
    model = build_model()
    model.load_state_dict(torch.load(os.path.join(ROOT, "models", "pretrained_emnist.pt")))
    weights = torch.cat([torch.full((len(own_x),), 0.5 / len(own_x)),
                         torch.full((len(emnist_x),), 0.5 / len(emnist_x))])
    return fit(model, torch.cat([own_x, emnist_x]), torch.cat([own_y, emnist_y]),
               weights, STEPS, lr=1e-3)


def accuracy(model, x, labels):
    return accuracy_score(labels, CLASSES[predict_proba(model, x).argmax(1)])


def main():
    torch.manual_seed(0)
    images, y = load_own()
    x, y_index = to_tensor(images), to_index(y)
    e_images, e_labels = load_emnist("train")
    e_x, e_y = to_tensor(e_images), to_index(e_labels)
    t_images, t_labels = load_emnist("test")
    t_x = to_tensor(t_images)
    print(f"Foto sendiri: {len(y)}, EMNIST: {len(e_y)}", flush=True)

    pred = np.empty_like(y)
    folds = []
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    for k, (tr, te) in enumerate(cv.split(y, y), 1):
        model = fine_tune(x[tr], y_index[tr], e_x, e_y)
        pred[te] = CLASSES[predict_proba(model, x[te]).argmax(1)]
        folds.append(accuracy_score(y[te], pred[te]))
        print(f"Fold {k}: {folds[-1]:.3f}", flush=True)
    print(classification_report(y, pred))

    print("Melatih model akhir...", flush=True)
    model = fine_tune(x, y_index, e_x, e_y)
    torch.save(model.state_dict(), os.path.join(ROOT, "models", "cnn.pt"))

    result = {"accuracy": round(accuracy_score(y, pred), 4),
              "macro_f1": round(f1_score(y, pred, average="macro"), 4),
              "accuracy_emnist_test": round(accuracy(model, t_x, t_labels), 4),
              "folds": [round(a, 4) for a in folds]}
    print(result)
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", "metrics_cnn.json"), "w") as f:
        json.dump(result, f, indent=2)

    plt.figure(figsize=(12, 10))
    sns.heatmap(confusion_matrix(y, pred, labels=CLASSES), cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Prediksi")
    plt.ylabel("Label asli")
    plt.title("CNN, 5-fold cross-validation")
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, "reports", "confusion_matrix_cnn.png"), dpi=120)
    print("Model CNN tersimpan.")


if __name__ == "__main__":
    main()
