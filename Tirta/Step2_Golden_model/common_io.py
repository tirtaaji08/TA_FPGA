# -*- coding: utf-8 -*-
"""Utilitas gambar: letterbox persegi (sama seperti pra-pemrosesan yang harus ditiru Mahasiswa A), pembacaan label YOLO."""
import os
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def list_images(path, limit=None, seed=0):
    if os.path.isfile(path) and path.endswith(".txt"):          # daftar path ala YOLOv5
        files = [l.strip() for l in open(path) if l.strip()]
    else:
        files = [os.path.join(path, f) for f in sorted(os.listdir(path)) if f.lower().endswith(IMG_EXT)]
    if limit and len(files) > limit:
        idx = np.random.default_rng(seed).permutation(len(files))[:limit]
        files = [files[i] for i in sorted(idx)]
    return files


def load_rgb(path):
    import cv2
    im = cv2.imread(path)
    if im is None:
        raise IOError(f"gagal membaca gambar: {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def letterbox(img, size=320, color=114):
    """Skala seragam (menjaga rasio) lalu pita abu-abu di sisi, hasil persegi size x size.
    Mengembalikan (gambar uint8 HxWx3, rasio, kiri, atas)."""
    import cv2
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    interp = cv2.INTER_LINEAR if r > 1 else cv2.INTER_AREA
    res = cv2.resize(img, (nw, nh), interpolation=interp) if (nh, nw) != (h, w) else img
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), color, np.uint8)
    out[top:top + nh, left:left + nw] = res
    return out, r, left, top


def to_chw(img_hwc):
    return np.ascontiguousarray(img_hwc.transpose(2, 0, 1))


def label_path(img_path):
    """images/xxx.jpg -> labels/xxx.txt (konvensi YOLOv5)."""
    p = img_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)
    return os.path.splitext(p)[0] + ".txt"


def read_labels(img_path, w, h):
    """Mengembalikan array [n,5] (kelas, x1, y1, x2, y2) dalam piksel gambar asli."""
    lp = label_path(img_path)
    if not os.path.isfile(lp):
        return np.zeros((0, 5))
    a = np.loadtxt(lp, ndmin=2)
    if a.size == 0:
        return np.zeros((0, 5))
    cls, cx, cy, bw, bh = a[:, 0], a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return np.stack([cls, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)


def read_labels_dir(img_path, w, h, labels_dir):
    stem = os.path.splitext(os.path.basename(img_path))[0]
    lp = os.path.join(labels_dir, stem + ".txt")
    if not os.path.isfile(lp):
        return np.zeros((0, 5))
    a = np.loadtxt(lp, ndmin=2)
    if a.size == 0:
        return np.zeros((0, 5))
    cls, cx, cy, bw, bh = a[:, 0], a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return np.stack([cls, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
