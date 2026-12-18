#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Langkah 2.5: mAP float vs INT8 (golden) pada data validasi berlabel (format YOLO: images/ dan labels/).
 
  python3 s2_03_eval_map.py --npz fused_params.npz --val /path/dataset/images/val \
          --calib /path/dataset/images/train --nc 2 --imgsz 320 --n-calib 100 --max-images 300
 
Mengukur: float (referensi), dan tiap konfigurasi INT8 (--cfg boleh berulang).
mAP di sini memakai pra-pemrosesan letterbox persegi 320x320 (sama dengan yang akan dibuat A), jadi bisa
berbeda sedikit dari val.py (yang memakai rect). Yang penting adalah SELISIH float vs INT8 pada evaluator yang sama.
"""
import argparse
import sys
import time
import numpy as np
import golden as G
from yolov5n_graph import build_graph
import common_io as IO
import metrics_map as M
from s2_02_compare import parse_cfg, DEFAULT_CFGS
 
EVAL_CFGS = ["act=lut,pre_bits=8", "act=lut,pre_bits=12", "act=pwl,pwl=12,pre_bits=12"]
# Ablasi satu-per-satu dari konfigurasi dasar (lut 12 bit ~ aktivasi ideal): mencari sumber penurunan mAP
PRESETS = {
    "ablate": ["act=lut,pre_bits=12",
               "act=lut,pre_bits=12,detect_out=int16",
               "act=lut,pre_bits=12,detect_out=acc",
               "act=lut,pre_bits=12,concat=rescale",
               "act=lut,pre_bits=12,concat=rescale,detect_out=int16"],
    "silu": ["act=lut,pre_bits=8,detect_out=int16", "act=lut,pre_bits=12,detect_out=int16",
             "act=pwl,pwl=8,pre_bits=8,detect_out=int16", "act=pwl,pwl=12,pre_bits=8,detect_out=int16",
             "act=pwl,pwl=12,pre_bits=12,detect_out=int16"],
}
 
 
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--val", required=True, help="folder gambar validasi (labels/ di samping images/)")
    ap.add_argument("--calib", default=None, help="folder gambar kalibrasi (default: sama dengan --val)")
    ap.add_argument("--labels-dir", default=None)
    ap.add_argument("--nc", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--n-calib", type=int, default=100)
    ap.add_argument("--max-images", type=int, default=300)
    ap.add_argument("--pct", type=float, default=99.99)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--cfg", action="append", default=None)
    ap.add_argument("--preset", choices=sorted(PRESETS), default=None, help="kumpulan konfigurasi siap pakai")
    ap.add_argument("--no-float", action="store_true")
    a = ap.parse_args()
 
    g = build_graph(a.imgsz, a.nc)
    params, meta = G.load_params(a.npz)
    G.check_params(g, params)
    anchors = meta["anchors_px"] if "anchors_px" in meta else None
    if anchors is None:
        print("[peringatan] anchors_px tidak ada di .npz; memakai anchor COCO bawaan. "
              "Jika model di-fine-tune dengan AutoAnchor hasil bisa salah.", file=sys.stderr)
        anchors = M.DEFAULT_ANCHORS_PX
    anchors = np.asarray(anchors, dtype=np.float64)
 
    cal_files = IO.list_images(a.calib or a.val, a.n_calib, seed=1)
    cal = []
    for f in cal_files:
        im, *_ = IO.letterbox(IO.load_rgb(f), a.imgsz)
        cal.append(IO.to_chw(im))
    stats = G.calibrate(g, params, cal, a.pct)
    print(f"kalibrasi: {len(cal)} gambar")
 
    files = IO.list_images(a.val, a.max_images, seed=0)
    cfg_names = a.cfg or (PRESETS[a.preset] if a.preset else EVAL_CFGS)
    runs = [] if a.no_float else [("float", None)]
    runs += [(c, G.make_int_backend(g, params, stats, parse_cfg(c))[0]) for c in cfg_names]
    accs = {n: M.MapAccumulator() for n, _ in runs}
    fb = G.FloatBackend(params)
    t0 = time.time()
    for n_img, f in enumerate(files, 1):
        rgb = IO.load_rgb(f)
        h0, w0 = rgb.shape[:2]
        im, r, left, top = IO.letterbox(rgb, a.imgsz)
        lab = IO.read_labels(f, w0, h0) if a.labels_dir is None else IO.read_labels_dir(f, w0, h0, a.labels_dir)
        lab[:, [1, 3]] = lab[:, [1, 3]] * r + left
        lab[:, [2, 4]] = lab[:, [2, 4]] * r + top
        px = IO.to_chw(im)
        for name, be in runs:
            if be is None:
                T = G.run_graph(g, fb, px.astype(np.float64) / 255.0)
                outs = [T[d] for d in g["outputs"]]
            else:
                T = G.run_int(g, be, px)
                outs = [G.dequant(T[d]) for d in g["outputs"]]
            det = M.nms(M.decode(outs, anchors, a.nc, a.imgsz), a.conf, a.iou)
            accs[name].add(det, lab)
        if n_img % 20 == 0:
            print(f"  {n_img}/{len(files)} gambar ({(time.time() - t0) / n_img:.1f} s/gambar)", file=sys.stderr)
 
    print(f"\nmAP pada {len(files)} gambar (letterbox {a.imgsz}x{a.imgsz}, conf>{a.conf}, NMS IoU {a.iou}):\n")
    print("| konfigurasi | mAP@0.5 | mAP@0.5:0.95 | selisih mAP@0.5 | selisih mAP@0.5:0.95 |")
    print("|---|---|---|---|---|")
    base50 = base = None
    results = {}
    for name, _ in runs:
        m50, m, per = accs[name].result()
        results[name] = per
        if name == "float":
            base50, base = m50, m
        d50 = "" if base is None or name == "float" else f"{100 * (m50 - base50):+.2f} poin"
        d = "" if base is None or name == "float" else f"{100 * (m - base):+.2f} poin"
        print(f"| `{name}` | {100 * m50:.2f}% | {100 * m:.2f}% | {d50} | {d} |")
    classes = sorted({c for per in results.values() for c in per})
    if classes:
        print("\nAP@0.5:0.95 per kelas (indeks kelas sesuai data.yaml):\n")
        print("| konfigurasi | " + " | ".join(f"kelas {c}" for c in classes) + " |")
        print("|---|" + "---|" * len(classes))
        for name, _ in runs:
            print(f"| `{name}` | " + " | ".join(f"{100 * results[name].get(c, (0, 0))[1]:.2f}%" for c in classes) + " |")
    print(f"\nJumlah gambar: {len(files)}. Catatan: bila mAP@0.5 sudah jenuh (mendekati 100%), bacalah mAP@0.5:0.95.")
 
 
if __name__ == "__main__":
    main()
 