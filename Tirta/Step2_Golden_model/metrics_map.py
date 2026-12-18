# -*- coding: utf-8 -*-
"""Decode keluaran Detect, NMS, dan mAP (mengikuti logika val.py YOLOv5: 10 ambang IoU, interpolasi 101 titik)."""
import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz
DEFAULT_ANCHORS_PX = np.array([[[10, 13], [16, 30], [33, 23]],
                               [[30, 61], [62, 45], [59, 119]],
                               [[116, 90], [156, 198], [373, 326]]], dtype=np.float64)   # anchor COCO bawaan (piksel)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def decode(outs, anchors_px, nc, imgsz):
    """outs: daftar 3 array [na*(5+nc), H, W] (float). Hasil [N, 5+nc]: cx, cy, w, h, obj, cls... (piksel gambar masukan)."""
    no = 5 + nc
    res = []
    for o, anc in zip(outs, anchors_px):
        na = anc.shape[0]
        C, H, W = o.shape
        assert C == na * no, f"channel Detect {C} != {na}*{no}: cek nilai --nc"
        stride = imgsz / H
        y = sigmoid(o.reshape(na, no, H, W).transpose(0, 2, 3, 1))          # [na,H,W,no]
        gy, gx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        grid = np.stack([gx, gy], -1)[None]                                   # [1,H,W,2]
        xy = (y[..., 0:2] * 2 - 0.5 + grid) * stride
        wh = (y[..., 2:4] * 2) ** 2 * anc[:, None, None, :]
        res.append(np.concatenate([xy, wh, y[..., 4:]], -1).reshape(-1, no))
    return np.concatenate(res, 0)


def box_iou(a, b):
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


def nms(pred, conf_thres=0.001, iou_thres=0.6, max_det=300, multi_label=True, topk=3000):
    """pred [N,5+nc] -> [n,6] (x1,y1,x2,y2,conf,cls). NMS per kelas."""
    nc = pred.shape[1] - 5
    obj = pred[:, 4]
    m = obj > conf_thres
    pred = pred[m]
    if not len(pred):
        return np.zeros((0, 6))
    scores = pred[:, 5:] * pred[:, 4:5]
    xyxy = np.concatenate([pred[:, :2] - pred[:, 2:4] / 2, pred[:, :2] + pred[:, 2:4] / 2], 1)
    if multi_label:
        i, j = np.nonzero(scores > conf_thres)
        det = np.concatenate([xyxy[i], scores[i, j][:, None], j[:, None].astype(np.float64)], 1)
    else:
        j = scores.argmax(1)
        conf = scores[np.arange(len(j)), j]
        det = np.concatenate([xyxy, conf[:, None], j[:, None].astype(np.float64)], 1)[conf > conf_thres]
    if not len(det):
        return np.zeros((0, 6))
    det = det[det[:, 4].argsort()[::-1][:topk]]
    boxes = det[:, :4] + det[:, 5:6] * 4096.0              # offset per kelas => NMS per kelas
    keep, idx = [], np.arange(len(det))
    while len(idx) and len(keep) < max_det:
        k = idx[0]
        keep.append(k)
        if len(idx) == 1:
            break
        iou = box_iou(boxes[k:k + 1], boxes[idx[1:]])[0]
        idx = idx[1:][iou <= iou_thres]
    return det[keep]


def process_batch(det, lab, iouv):
    """det [N,6], lab [M,5] (cls,x1,y1,x2,y2) -> bool [N, len(iouv)] benar/salah per ambang IoU."""
    correct = np.zeros((det.shape[0], len(iouv)), dtype=bool)
    if det.shape[0] == 0 or lab.shape[0] == 0:
        return correct
    iou = box_iou(lab[:, 1:], det[:, :4])
    x = np.nonzero((iou >= iouv[0]) & (lab[:, 0:1] == det[:, 5][None]))
    if x[0].shape[0]:
        matches = np.concatenate([np.stack(x, 1), iou[x[0], x[1]][:, None]], 1)
        if x[0].shape[0] > 1:
            matches = matches[matches[:, 2].argsort()[::-1]]
            matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
            matches = matches[matches[:, 2].argsort()[::-1]]
            matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        correct[matches[:, 1].astype(int)] = matches[:, 2:3] >= iouv
    return correct


def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return _trapz(np.interp(x, mrec, mpre), x)


def ap_per_class(tp, conf, pred_cls, target_cls):
    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]
    classes, nt = np.unique(target_cls, return_counts=True)
    ap = np.zeros((len(classes), tp.shape[1]))
    for ci, c in enumerate(classes):
        sel = pred_cls == c
        n_l, n_p = nt[ci], sel.sum()
        if n_p == 0 or n_l == 0:
            continue
        fpc = (1 - tp[sel]).cumsum(0)
        tpc = tp[sel].cumsum(0)
        recall = tpc / (n_l + 1e-16)
        precision = tpc / (tpc + fpc)
        for j in range(tp.shape[1]):
            ap[ci, j] = compute_ap(recall[:, j], precision[:, j])
    return classes, ap


class MapAccumulator:
    def __init__(self):
        self.iouv = np.linspace(0.5, 0.95, 10)
        self.tp, self.conf, self.pcls, self.tcls = [], [], [], []

    def add(self, det, lab):
        self.tp.append(process_batch(det, lab, self.iouv))
        self.conf.append(det[:, 4])
        self.pcls.append(det[:, 5])
        self.tcls.append(lab[:, 0])

    def result(self):
        tp = np.concatenate(self.tp) if self.tp else np.zeros((0, 10), bool)
        conf, pcls = np.concatenate(self.conf), np.concatenate(self.pcls)
        tcls = np.concatenate(self.tcls)
        if not len(tcls):
            return 0.0, 0.0, {}
        classes, ap = ap_per_class(tp, conf, pcls, tcls)
        per = {int(c): (float(ap[i, 0]), float(ap[i].mean())) for i, c in enumerate(classes)}
        return float(ap[:, 0].mean()), float(ap.mean()), per
