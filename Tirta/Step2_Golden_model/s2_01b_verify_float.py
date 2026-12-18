#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Langkah 2.2b: buktikan golden FLOAT = PyTorch (keluaran Detect mentah pada gambar acak yang sama).
  python3 s2_01b_verify_float.py --npz fused_params.npz
Harus ada galat relatif < 1e-4. Jika tidak, graf/aktivasi/urutan berbeda dari modelmu -> perbaiki dulu sebelum lanjut.
"""
import argparse
import sys
import numpy as np
import golden as G
from yolov5n_graph import build_graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    a = ap.parse_args()
    params, meta = G.load_params(a.npz)
    nc, imgsz = int(meta["nc"]), int(meta["imgsz"])
    g = build_graph(imgsz, nc)
    G.check_params(g, params)
    img = meta["check_img"].astype(np.float64) / 255.0
    T = G.run_graph(g, G.FloatBackend(params), img)
    ok = True
    for k, d in enumerate(g["outputs"]):
        ref = meta[f"ref_D{k}"].astype(np.float64)
        err = np.abs(T[d] - ref).max()
        rel = err / (np.abs(ref).max() + 1e-12)
        ok &= rel < 1e-4
        print(f"{d}: galat maks {err:.3e}, relatif {rel:.2e}  {'LULUS' if rel < 1e-4 else 'GAGAL'}")
    print("golden float = PyTorch" if ok else "TIDAK COCOK dengan PyTorch")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
