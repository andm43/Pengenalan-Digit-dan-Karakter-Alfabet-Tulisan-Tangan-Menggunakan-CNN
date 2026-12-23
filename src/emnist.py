"""Data EMNIST Balanced: tulisan tangan banyak orang, satu karakter per gambar.

dataset/emnist_subset.npz berisi 500 gambar latih dan 50 gambar uji per kelas EMNIST.
Untuk membuatnya ulang dari gzip.zip resmi NIST:
    python -m src.emnist D:/Daily/emnist/gzip.zip
"""
import gzip
import os
import sys
import zipfile

import cv2
import numpy as np

SUBSET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "dataset", "emnist_subset.npz")
N_TRAIN = 500
TEST = slice(100, 150)  # posisi gambar uji setelah diacak, tidak pernah ikut dilatih


def to_64(img, size=64, pad=6):
    """Samakan format EMNIST 28x28 dengan hasil src/preprocess.py."""
    big = cv2.resize(img, (112, 112), interpolation=cv2.INTER_CUBIC)
    mask = (big > 100).astype(np.uint8) * 255
    out = np.zeros((size, size), np.uint8)
    ys, xs = np.nonzero(mask)
    if len(xs):
        char = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h, w = char.shape
        s = (size - 2 * pad) / max(h, w)
        char = cv2.resize(char, (max(1, round(w * s)), max(1, round(h * s))),
                          interpolation=cv2.INTER_AREA)
        y, x = (size - char.shape[0]) // 2, (size - char.shape[1]) // 2
        out[y:y + char.shape[0], x:x + char.shape[1]] = char
    return out.astype(np.float32) / 255.0


def load_emnist(part):
    """part: 'train' atau 'test'. Label huruf besar dan kecil digabung."""
    d = np.load(SUBSET)
    images, labels = d[part + "_images"], d[part + "_labels"]
    return [to_64(img) for img in images], np.array([c.lower() for c in labels])


def read_zip(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        def read(name):
            return z.read("gzip/emnist-balanced-" + name)
        images = np.frombuffer(gzip.decompress(read("train-images-idx3-ubyte.gz")), np.uint8, offset=16)
        codes = np.frombuffer(gzip.decompress(read("train-labels-idx1-ubyte.gz")), np.uint8, offset=8)
        mapping = dict(line.split()[:2] for line in read("mapping.txt").decode().splitlines())
    images = images.reshape(-1, 28, 28).transpose(0, 2, 1)  # EMNIST tersimpan terputar
    names = np.array([chr(int(mapping[str(c)])) for c in codes])

    rng = np.random.default_rng(42)
    train, test = [], []
    for code in np.unique(codes):
        order = rng.permutation(np.where(codes == code)[0])
        test.append(order[TEST])
        train.append(np.delete(order, TEST))
    return images, names, train, np.concatenate(test)


def make_subset(zip_path):
    images, names, train, test = read_zip(zip_path)
    train = np.concatenate([t[:N_TRAIN] for t in train])
    np.savez_compressed(SUBSET, train_images=images[train], train_labels=names[train],
                        test_images=images[test], test_labels=names[test])
    print(f"{len(train)} gambar latih dan {len(test)} gambar uji disimpan di {SUBSET}")


if __name__ == "__main__":
    make_subset(sys.argv[1])
