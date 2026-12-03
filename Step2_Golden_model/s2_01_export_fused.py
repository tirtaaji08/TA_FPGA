#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Langkah 2.2: ekspor bobot float yang BN-nya sudah dilebur ke file .npz untuk golden model.
Butuh PyTorch dan repo YOLOv5 (seperti dump_convs_torch.py).

  python3 s2_01_export_fused.py /path/best.pt --repo /path/yolov5 --imgsz 320 --out fused_params.npz

Isi .npz: w0..w59 [cout,cin,k,k], b0..b59 [cout], anchors_px [3,3,2], nc, imgsz,
          check_img (uint8 [3,H,W] acak) dan ref_D0..ref_D2 (keluaran Detect mentah PyTorch untuk gambar itu),
          dipakai s2_01b_verify_float.py untuk membuktikan golden float = PyTorch.
(Belum kuuji karena sandboxku tidak punya PyTorch; logikanya sama dengan dump_convs_torch.py yang sudah kamu jalankan.)
"""
import argparse
import os
import sys
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--out", default="fused_params.npz")
    a = ap.parse_args()

    if a.repo:
        if not os.path.isdir(os.path.join(a.repo, "models")):
            sys.exit(f"[galat] '{a.repo}' tidak berisi folder models/")
        sys.path.insert(0, os.path.abspath(a.repo))
    else:
        sys.path.insert(0, os.getcwd())
    try:
        import models.yolo  # noqa: F401
    except ModuleNotFoundError as e:
        sys.exit(f"[galat] impor repo gagal, paket hilang: '{e.name}'. Pasang dengan: pip install {e.name} "
                 f"atau pip install -r <repo>/requirements.txt")
    import torch
    import torch.nn as nn

    try:
        ckpt = torch.load(a.weights, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(a.weights, map_location="cpu")
    model = (ckpt.get("ema") or ckpt["model"]).float().eval()
    model.fuse()                                         # Conv+BN -> Conv dengan bias
    det = model.model[-1]
    acts = {}
    for m in model.modules():
        if isinstance(m, (nn.SiLU, nn.ReLU, nn.LeakyReLU, nn.Hardswish, nn.ReLU6)):
            acts[type(m).__name__] = acts.get(type(m).__name__, 0) + 1
    print("aktivasi di model:", acts)
    if set(acts) - {"SiLU"}:
        print("[peringatan] ada aktivasi selain SiLU; graf golden mengasumsikan SiLU di semua Conv.")

    convs, outs = [], []

    def hook(m, i, o):
        convs.append(m)
        outs.append(o.detach().cpu().numpy()[0])

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            m.register_forward_hook(hook)
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (3, a.imgsz, a.imgsz)).astype(np.uint8)
    with torch.no_grad():
        model(torch.from_numpy(img).float()[None] / 255.0)
    print(f"{len(convs)} konvolusi (urutan eksekusi)")
    d = {}
    for i, m in enumerate(convs):
        d[f"w{i}"] = m.weight.detach().cpu().numpy().astype(np.float32)
        d[f"b{i}"] = (m.bias.detach().cpu().numpy() if m.bias is not None else np.zeros(m.out_channels)).astype(np.float32)
    d["anchors_px"] = (det.anchors * det.stride.view(-1, 1, 1)).detach().cpu().numpy().astype(np.float64)
    d["nc"] = np.array(int(det.nc))
    d["imgsz"] = np.array(a.imgsz)
    d["check_img"] = img
    for k in range(3):
        d[f"ref_D{k}"] = outs[-3 + k].astype(np.float32)
    np.savez_compressed(a.out, **d)
    print(f"nc = {int(det.nc)}; anchors (piksel) =\n{d['anchors_px']}")
    print(f"[tersimpan] {a.out}")


if __name__ == "__main__":
    main()
