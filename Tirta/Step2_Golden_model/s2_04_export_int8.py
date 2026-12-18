#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Langkah 2.7: ekspor parameter INT8 final + test vector untuk RTL, setelah konfigurasi diputuskan.
 
  python3 s2_04_export_int8.py --npz fused_params.npz --calib /path/gambar_kalibrasi --nc 2 --imgsz 320 \
          --cfg "act=lut,pre_bits=12,concat=unify,detect_out=int16" --out-dir int8_export \
          --vec-image /path/satu_gambar.jpg --vec-tensors L0,L1,L2,D0
 
Keluaran di --out-dir:
  int8_params.npz      semua parameter (qw int8, bias int32, M0, n, LUT) per konvolusi, untuk skrip Python lain
  ops_int8.csv         urutan operasi lengkap: masukan, keluaran, skala (bahan descriptor untuk A dan B)
  scales.json          skala tiap tensor
  mem/convXX_w.mem     bobot int8, hex 2 digit per baris, urutan [cout][cin][kh][kw]  ($readmemh)
  mem/convXX_b.mem     bias int32 (hex 8 digit)
  mem/convXX_m0.mem    pengali M0 per channel keluaran (hex 4 digit untuk mbits=16)
  mem/convXX_n.mem     geser kanan n per channel (hex 2 digit)
  mem/convXX_lut.mem   tabel aktivasi 2^pre_bits entri (jika act=lut)
  mem/convXX_pwlref.mem  keluaran PWL golden untuk setiap nilai pre-aktivasi, 2^pre_bits entri (jika act=pwl);
                         ini acuan bit-exact untuk memverifikasi RTL PWL (koefisien segmen dicocokkan terhadap tabel ini)
  pwl_breaks.json      titik pemisah segmen PWL (nilai nyata, domain pre-aktivasi)
  export_config.json   cfg, pct, jumlah gambar kalibrasi yang dipakai (jejak audit)
  vec/                 test vector satu gambar: masukan piksel dan keluaran tensor terpilih (hex, [C][H][W])
Format ini baru bahan mentah: tata letak memori final ditentukan bersama B setelah rencana memori jadi.
"""
import argparse
import csv
import json
import os
import sys
import numpy as np
import golden as G
import qops as Q
from yolov5n_graph import build_graph
import common_io as IO
from s2_02_compare import parse_cfg
 
 
def hexw(arr, width):
    fmt = "{:0%dX}" % width
    mask = (1 << (4 * width)) - 1
    return "\n".join(fmt.format(int(v) & mask) for v in np.asarray(arr).ravel().tolist()) + "\n"
 
 
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--nc", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--n-calib", type=int, default=100)
    ap.add_argument("--pct", type=float, default=99.99)
    ap.add_argument("--cfg", default="act=lut,pre_bits=12,concat=unify,detect_out=int16")
    ap.add_argument("--out-dir", default="int8_export")
    ap.add_argument("--vec-image", default=None, help="satu gambar untuk test vector (default: gambar pertama --calib)")
    ap.add_argument("--vec-tensors", default="L0,L1,L2,D0,D1,D2")
    a = ap.parse_args()
 
    g = build_graph(a.imgsz, a.nc)
    params, meta = G.load_params(a.npz)
    G.check_params(g, params)
    cfg = parse_cfg(a.cfg)
    files = IO.list_images(a.calib, a.n_calib, seed=1)
    cal = [IO.to_chw(IO.letterbox(IO.load_rgb(f), a.imgsz)[0]) for f in files]
    stats = G.calibrate(g, params, cal, a.pct)
    ib, sc = G.make_int_backend(g, params, stats, cfg)
    os.makedirs(os.path.join(a.out_dir, "mem"), exist_ok=True)
    os.makedirs(os.path.join(a.out_dir, "vec"), exist_ok=True)
    mb = ib.cfg["mbits"]
 
    store = {}
    rows = []
    for op in g["ops"]:
        ins = op["inputs"]
        row = dict(op=op["op"], layer=op["layer"], name=op["name"], key=op.get("key", ""),
                   in0=ins[0], in1=ins[1] if len(ins) > 1 else "", out=op["output"],
                   s_in0=sc.get(ins[0], ""), out_scale=sc.get(op["output"], ""))
        if op["op"] == "conv":
            k = op["key"]
            d = ib.prep[k]
            pre = f"conv{k:02d}"
            row.update(cin=op["cin"], cout=op["cout"], k=op["k"], stride=op["s"], pad=op["p"], act=int(op["act"]),
                       s_pre=d.get("spre", ""))
            with open(f"{a.out_dir}/mem/{pre}_w.mem", "w") as fh:
                fh.write(hexw(d["qw_int"], 2))
            with open(f"{a.out_dir}/mem/{pre}_b.mem", "w") as fh:
                fh.write(hexw(d["bias_q"], 8))
            store[f"{pre}_qw"] = d["qw_int"].astype(np.int8)
            store[f"{pre}_bias"] = d["bias_q"].astype(np.int32)
            if "so_det" in d:
                store[f"{pre}_so_det"] = np.asarray(d["so_det"], dtype=np.float64)
            if "M0" in d:
                with open(f"{a.out_dir}/mem/{pre}_m0.mem", "w") as fh:
                    fh.write(hexw(d["M0"], (mb + 3) // 4))
                with open(f"{a.out_dir}/mem/{pre}_n.mem", "w") as fh:
                    fh.write(hexw(d["n"], 2))
                store[f"{pre}_M0"], store[f"{pre}_n"] = d["M0"], d["n"]
            if "lut" in d:
                with open(f"{a.out_dir}/mem/{pre}_lut.mem", "w") as fh:
                    fh.write(hexw(d["lut"], 2))
                store[f"{pre}_lut"] = d["lut"].astype(np.int8)
            elif op["act"] and ib.cfg["act"] == "pwl":
                # golden PWL: y = pwl_eval(qp * spre) lalu kuantisasi ke INT8 dengan skala keluaran 'so'.
                # Dengan pre_bits terbatas, hasilnya fungsi diskrit qp -> q, ditabelkan di sini sebagai acuan.
                qp = np.arange(ib.pre_lo, ib.pre_hi + 1, dtype=np.int64)
                y = Q.pwl_eval(qp * d["spre"], ib.breaks)
                ref = np.clip(np.rint(y / d["so"]), -128, 127).astype(np.int64)
                with open(f"{a.out_dir}/mem/{pre}_pwlref.mem", "w") as fh:
                    fh.write(hexw(ref, 2))
                store[f"{pre}_pwlref"] = ref.astype(np.int8)
                store[f"{pre}_spre"] = np.asarray(d["spre"], dtype=np.float64)
                store[f"{pre}_so"] = np.asarray(d["so"], dtype=np.float64)
        elif op["op"] == "add":
            row.update(s_in1=sc[ins[1]])
        elif op["op"] == "concat":
            row.update(s_in1=";".join(str(sc[i]) for i in ins))
        rows.append(row)
    if ib.cfg["act"] == "pwl":
        brk = np.asarray(ib.breaks, dtype=np.float64)
        store["pwl_breaks"] = brk
        json.dump([float(v) for v in brk], open(f"{a.out_dir}/pwl_breaks.json", "w"), indent=1)
    json.dump(dict(cfg=a.cfg, resolved_cfg={k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in ib.cfg.items()},
                   pct=a.pct, n_calib=a.n_calib, imgsz=a.imgsz, nc=a.nc, npz=a.npz),
              open(f"{a.out_dir}/export_config.json", "w"), indent=1)
    np.savez_compressed(f"{a.out_dir}/int8_params.npz", **store)
    json.dump({k: float(v) for k, v in sc.items()}, open(f"{a.out_dir}/scales.json", "w"), indent=1)
    cols = ["op", "layer", "name", "key", "in0", "in1", "out", "cin", "cout", "k", "stride", "pad", "act",
            "s_in0", "s_in1", "s_pre", "out_scale"]
    with open(f"{a.out_dir}/ops_int8.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
 
    vf = a.vec_image or files[0]
    px = IO.to_chw(IO.letterbox(IO.load_rgb(vf), a.imgsz)[0])
    T = G.run_int(g, ib, px)
    with open(f"{a.out_dir}/vec/img.mem", "w") as fh:
        fh.write(hexw(px, 2))
    for nm in [t.strip() for t in a.vec_tensors.split(",") if t.strip()]:
        if nm not in T:
            print(f"[peringatan] tensor '{nm}' tidak ada", file=sys.stderr)
            continue
        q, s = T[nm]
        if s is None:
            continue
        width = (int(ib.cfg["det_bits"]) + 3) // 4 if nm.startswith("D") else 2
        with open(f"{a.out_dir}/vec/{nm}.mem", "w") as fh:
            fh.write(hexw(q, width))
        sv = np.ravel(s)
        stxt = f"{sv[0]:.6g}" if np.allclose(sv, sv[0]) else "per-channel (lihat int8_params.npz)"
        print(f"vec/{nm}.mem  bentuk {q.shape}  skala {stxt}  lebar hex {width}")
    print(f"gambar vektor: {vf}\n[tersimpan] {a.out_dir}/ (mem/, vec/, ops_int8.csv, int8_params.npz, scales.json)")
 
 
if __name__ == "__main__":
    main()
 