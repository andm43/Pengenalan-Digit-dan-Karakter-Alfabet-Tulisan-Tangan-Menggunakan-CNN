"""Preprocessing: foto tulisan tangan -> karakter putih di latar hitam, 64x64.

Langkah: ratakan pencahayaan, threshold Otsu, buang garis kertas bergaris,
ambil karakter di tengah (termasuk titik i/j), lalu resize tanpa mengubah rasio.
"""
import cv2
import numpy as np

SIDE = 384  # semua foto disamakan dulu ke ukuran ini


def binarize(img):
    s = SIDE / max(img.shape)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=interp)
    img = cv2.medianBlur(img, 5)

    # Perkirakan warna kertas, lalu ambil selisihnya. Bayangan ikut hilang.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (107, 107))
    paper = cv2.GaussianBlur(cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel), (47, 47), 0)
    ink = cv2.GaussianBlur(cv2.subtract(paper, img), (5, 5), 0)

    t, _ = cv2.threshold(ink, 0, 255, cv2.THRESH_OTSU)
    return (ink > max(t * 0.85, 8)).astype(np.uint8) * 255, ink


def remove_paper_lines(mask, ink):
    """Hapus garis mendatar sepanjang kertas, tanpa menghapus goresan yang menempel di garis."""
    h, w = mask.shape
    horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, w // 6), np.uint8))
    joined = cv2.morphologyEx(horizontal, cv2.MORPH_CLOSE, np.ones((7, w // 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    lines = np.zeros_like(mask)
    for i in range(1, n):
        ww, hh = stats[i][2], stats[i][3]
        if ww > 0.72 * w and hh < 0.12 * h:
            line = ((labels == i) & (horizontal > 0)).astype(np.uint8)
            lines |= cv2.dilate(line, np.ones((7, 5), np.uint8))
    lines = lines > 0
    out = mask.copy()
    out[lines] = 0
    pen = ink[out > 0]
    if lines.any() and pen.size > 50:
        # Tinta pulpen lebih gelap daripada garis kertas: kembalikan goresan yang tertutup garis.
        limit = max(0.6 * np.percentile(pen, 75), 1.35 * np.median(ink[lines & (mask > 0)]))
        out[lines & (ink > limit)] = 255
        # Sambungkan goresan tipis yang terpotong tepat di garis.
        bridge = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((13, 3), np.uint8))
        out[lines & (bridge > 0)] = 255
    return out


def keep_character(mask):
    """Pilih komponen besar di dekat tengah, plus bagian kecil di dekatnya."""
    h, w = mask.shape
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return mask

    scores = []
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        dist = np.hypot((centers[i][0] - w / 2) / w, (centers[i][1] - h / 2) / h)
        touches_edge = x <= 1 or y <= 1 or x + ww >= w - 1 or y + hh >= h - 1
        score = area * np.exp(-6 * dist ** 2)
        score *= 0.25 if touches_edge else 1
        score *= 0.15 if ww > 5 * hh else 1
        scores.append(score)

    best = int(np.argmax(scores)) + 1
    x, y, ww, hh, area = stats[best]
    size = max(ww, hh)
    keep = labels == best
    for i in range(1, n):
        if i == best:
            continue
        X, Y, W, H, A = stats[i]
        gap_x = max(X - (x + ww), x - (X + W), 0)
        gap_y = max(Y - (y + hh), y - (Y + H), 0)
        is_line = W > 3.5 * H  # sisa potongan garis kertas
        at_edge = X <= 1 or Y <= 1 or X + W >= w - 1 or Y + H >= h - 1  # noda tepi foto
        if A > 0.03 * area and gap_x < 0.15 * size and gap_y < 0.45 * size and not is_line and not at_edge:
            keep |= labels == i
    return keep.astype(np.uint8) * 255


def preprocess_array(img, size=64, pad=6):
    """Input: array grayscale. Output: float32 (size, size) bernilai 0-1."""
    mask = keep_character(remove_paper_lines(*binarize(img)))
    out = np.zeros((size, size), np.uint8)
    ys, xs = np.nonzero(mask)
    if len(xs):
        char = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h, w = char.shape
        s = (size - 2 * pad) / max(h, w)
        char = cv2.resize(char, (max(1, round(w * s)), max(1, round(h * s))),
                          interpolation=cv2.INTER_AREA)
        y = (size - char.shape[0]) // 2
        x = (size - char.shape[1]) // 2
        out[y:y + char.shape[0], x:x + char.shape[1]] = char
    return out.astype(np.float32) / 255.0


def preprocess_img(path, size=(64, 64)):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return None if img is None else preprocess_array(img, size[0])
