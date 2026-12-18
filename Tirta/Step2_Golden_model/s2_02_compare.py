#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Langkah 2.3: kalibrasi + bandingkan golden INT8 terhadap float, tanpa perlu label.
 
  python3 s2_02_compare.py --npz fused_params.npz --images /path/gambar_tomat --nc 2 --imgsz 320 \
          --n-calib 100 --n-eval 20
 
Keluaran:
  - tabel per konfigurasi (SQNR dan cosine keluaran Detect, makin besar makin baik)
  - tensor_sqnr.csv : SQNR per tensor untuk konfigurasi pertama (mencari layer yang paling merusak)
  - scales.json     : skala per tensor untuk konfigurasi pertama
Konfigurasi bisa diubah dengan --cfg "act=lut,pre_bits=8,concat=unify" (boleh berulang).
Catatan: ini ukuran galat numerik, BUKAN mAP. mAP diukur dengan s2_03_eval_map.py.
"""
import argparse
import csv
import json
import sys
import time
import numpy as np
import golden as G
from yolov5n_graph import build_graph
import common_io as IO
 
DEFAULT_CFGS = [
    "act=float,concat=unify",
    "act=lut,pre_bits=8",
    "act=lut,pre_bits=12",
    "act=pwl,pwl=8,pre_bits=12",
    "act=pwl,pwl=12,pre_bits=12",
    "act=pwl,pwl=16,pre_bits=12",
    "act=lut,pre_bits=8,concat=rescale",
    "act=lut,pre_bits=8,detect_out=acc",
    "act=lut,pre_bits=12,detect_out=int16",
]
 
 
def parse_cfg(s):
    cfg = {}
    for kv in s.split(","):
        k, v = kv.split("=")
        cfg[k.strip()] = int(v) if v.strip().lstrip("-").isdigit() else v.strip()
    return cfg
 
 
def load_images(files, size):
    out = []
    for f in files:
        im, *_ = IO.letterbox(IO.load_rgb(f), size)
        out.append(IO.to_chw(im))
    return out
 
 
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", default=None, help="parameter dari s2_01_export_fused.py")
    ap.add_argument("--images", default=None, help="folder gambar atau berkas .txt berisi daftar path")
    ap.add_argument("--nc", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--n-calib", type=int, default=100)
    ap.add_argument("--n-eval", type=int, default=20, help="gambar untuk perbandingan (diambil terpisah dari kalibrasi)")
    ap.add_argument("--pct", type=float, default=99.99, help="persentil kalibrasi (100 = min/max)")
    ap.add_argument("--agg", default="mean", choices=["mean", "max"])
    ap.add_argument("--cfg", action="append", default=None)
    ap.add_argument("--out-prefix", default="")
    ap.add_argument("--synthetic", action="store_true", help="uji kode: parameter dan gambar acak")
    a = ap.parse_args()
 
    g = build_graph(a.imgsz, a.nc)
    if a.synthetic:
        r = np.random.default_rng(0)
        imgs_all = [np.clip(r.normal(110, 60, (3, a.imgsz, a.imgsz)), 0, 255).astype(np.uint8)
                    for _ in range(a.n_calib + a.n_eval)]
        params = G.random_params(g, 0, imgs_all)
    else:
        if not (a.npz and a.images):
            sys.exit("Butuh --npz dan --images (atau --synthetic untuk uji kode).")
        params, meta = G.load_params(a.npz)
        G.check_params(g, params)
        files = IO.list_images(a.images, a.n_calib + a.n_eval, seed=0)
        if len(files) < a.n_calib + a.n_eval:
            print(f"[peringatan] hanya {len(files)} gambar; kalibrasi dan evaluasi akan berbagi gambar", file=sys.stderr)
        imgs_all = load_images(files, a.imgsz)
    calib = imgs_all[:a.n_calib]
    ev = imgs_all[a.n_calib:a.n_calib + a.n_eval] or imgs_all[-a.n_eval:]
    print(f"kalibrasi: {len(calib)} gambar; perbandingan: {len(ev)} gambar; imgsz {a.imgsz}; nc {a.nc}")
 
    t0 = time.time()
    stats = G.calibrate(g, params, calib, a.pct, a.agg)
    print(f"kalibrasi selesai ({time.time() - t0:.0f} s, {len(stats)} statistik tensor)")
 
    fb = G.FloatBackend(params)
    floats = [G.run_graph(g, fb, im.astype(np.float64) / 255.0) for im in ev]
 
    cfgs = [parse_cfg(c) for c in (a.cfg or DEFAULT_CFGS)]
    names = a.cfg or DEFAULT_CFGS
    print("\n| konfigurasi | SQNR Detect (dB) | cosine Detect | waktu/gambar |")
    print("|---|---|---|---|")
    first = None
    no = 5 + a.nc
    groups = {"box": slice(0, 4), "obj": slice(4, 5), "cls": slice(5, no)}
    grp_rows = []
    for nm, cfg in zip(names, cfgs):
        ib, sc = G.make_int_backend(g, params, stats, cfg)
        gs = {k: [0.0, 0.0] for k in groups}
        sig = err = 0.0
        dots = n1 = n2 = 0.0
        per_t = {}
        t0 = time.time()
        for im, tf in zip(ev, floats):
            ti = G.run_int(g, ib, im)
            for d in g["outputs"]:
                f, q = tf[d], G.dequant(ti[d])
                sig += (f ** 2).sum(); err += ((f - q) ** 2).sum()
                f4, q4 = f.reshape(3, no, *f.shape[1:]), q.reshape(3, no, *q.shape[1:])
                for k, sl in groups.items():
                    gs[k][0] += (f4[:, sl] ** 2).sum(); gs[k][1] += ((f4[:, sl] - q4[:, sl]) ** 2).sum()
                dots += (f * q).sum(); n1 += (f ** 2).sum(); n2 += (q ** 2).sum()
            if first is None:
                for k, v in ti.items():
                    if k == "img":
                        continue
                    f = tf[k]; q = G.dequant(v)
                    s, e, d_, a1, a2 = per_t.get(k, (0, 0, 0, 0, 0))
                    per_t[k] = (s + (f ** 2).sum(), e + ((f - q) ** 2).sum(), d_ + (f * q).sum(), a1 + (f ** 2).sum(), a2 + (q ** 2).sum())
        dt = (time.time() - t0) / len(ev)
        sq = 10 * np.log10(sig / (err + 1e-30))
        cs = dots / (np.sqrt(n1 * n2) + 1e-30)
        print(f"| `{nm}` | {sq:.1f} | {cs:.5f} | {dt:.1f} s |")
        grp_rows.append((nm, {k: 10 * np.log10(v[0] / (v[1] + 1e-30)) for k, v in gs.items()}))
        if first is None:
            first = (nm, per_t, sc)
    print("\nSQNR (dB) per kelompok channel Detect. 'box' = 4 channel koordinat kotak, 'obj' = objectness, 'cls' = kelas:")
    print("| konfigurasi | box | obj | cls |")
    print("|---|---|---|---|")
    for nm_, d_ in grp_rows:
        print(f"| `{nm_}` | {d_['box']:.1f} | {d_['obj']:.1f} | {d_['cls']:.1f} |")
    nm, per_t, sc = first
    opinfo = {o["output"]: (o["layer"], o["name"], o["op"]) for o in g["ops"]}
    with open(a.out_prefix + "tensor_sqnr.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["tensor", "layer", "op", "sqnr_dB", "cosine", "scale"])
        for k, (s, e, d_, a1, a2) in per_t.items():
            L, nme, op = opinfo.get(k, (-1, "", ""))
            wr.writerow([k, L, f"{op}:{nme}", f"{10 * np.log10(s / (e + 1e-30)):.1f}", f"{d_ / (np.sqrt(a1 * a2) + 1e-30):.5f}", f"{sc.get(k, 0):.6g}"])
    json.dump({k: float(v) for k, v in sc.items()}, open(a.out_prefix + "scales.json", "w"), indent=1)
    worst = sorted(per_t.items(), key=lambda kv: 10 * np.log10(kv[1][0] / (kv[1][1] + 1e-30)))[:5]
    print(f"\nTensor dengan SQNR terendah (konfigurasi `{nm}`):")
    for k, (s, e, *_r) in worst:
        print(f"  {k:12s} {opinfo.get(k, ('', '', ''))[1]:12s} {10 * np.log10(s / (e + 1e-30)):.1f} dB")
    print(f"\n[tersimpan] {a.out_prefix}tensor_sqnr.csv, {a.out_prefix}scales.json")
 
 
if __name__ == "__main__":
    main()
 