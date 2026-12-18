#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Uji mandiri golden model (tanpa PyTorch, tanpa data). Jalankan:  python3 selftest.py
Memeriksa hal-hal yang menjadi dasar desain RTL:
  1. graf cocok dengan daftar konvolusi langkah 1
  2. konv 6x6 stride 2 == pixel-unshuffle (12 channel) + konv 3x3 stride 1  (klaim yang kubuat di diskusi)
  3. requantisasi bilangan bulat dekat dengan hitungan float (galat <= 1 LSB) dan tidak meluap
  4. galat PWL (seragam vs titik pemisah teroptimasi) terhadap SiLU
  5. concat 'unify' tidak memerlukan penskalaan ulang (skala masukan sama)
"""
import sys
import numpy as np
import qops as Q
import golden as G
from yolov5n_graph import build_graph

ok_all = True


def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(("[LULUS] " if cond else "[GAGAL] ") + name + (f"  ({info})" if info else ""))


# 1. graf vs langkah 1
try:
    import yolov5n_step1 as s1
    for sz, nc in [(320, 2), (640, 80)]:
        g = build_graph(sz, nc)
        ops, _, _ = s1.build(sz, nc)
        a = [(o["cin"], o["cout"], o["k"], o["s"], o["hout"], o["wout"]) for o in ops if o["type"] == "CONV"]
        b = [(o["cin"], o["cout"], o["k"], o["s"], o["hout"], o["wout"]) for o in g["ops"] if o["op"] == "conv"]
        check(f"graf = daftar konvolusi langkah 1 ({sz}x{sz}, nc={nc})", a == b, f"{len(b)} konvolusi")
except ImportError:
    print("[LEWAT] yolov5n_step1.py tidak ada di folder ini; uji 1 dilewati")

# 2. 6x6 s2 == unshuffle + 3x3 s1
rng = np.random.default_rng(0)
x = rng.integers(0, 256, (3, 64, 64)).astype(np.float64)
w = rng.integers(-127, 128, (16, 3, 6, 6)).astype(np.float64)
ref = Q.conv2d(x, w, None, 2, 2)
xu = np.zeros((12, 32, 32))
for c in range(3):
    for a in range(2):
        for b in range(2):
            xu[c * 4 + a * 2 + b] = x[c, a::2, b::2]
wu = np.zeros((16, 12, 3, 3))
for c in range(3):
    for a in range(2):
        for b in range(2):
            for du in range(3):
                for dv in range(3):
                    wu[:, c * 4 + a * 2 + b, du, dv] = w[:, c, 2 * du + a, 2 * dv + b]
alt = Q.conv2d(xu, wu, None, 1, 1)
check("konv 6x6 s2 p2 == pixel-unshuffle + konv 3x3 s1 p1 (eksak)", ref.shape == alt.shape and np.array_equal(ref, alt),
      f"selisih maks {np.abs(ref - alt).max()}")

# 3. requantisasi
acc = rng.integers(-3_000_000, 3_000_000, (8, 20, 20)).astype(np.int64)
M = rng.uniform(1e-5, 5e-3, 8)
M0, n = Q.fixed_mult(M, 16)
y = Q.requant(acc, M0, n, -128, 127)
yf = np.clip(np.floor(acc * M[:, None, None] + 0.5), -128, 127)
check("requantisasi 16-bit: selisih terhadap float <= 1 LSB", np.abs(y - yf).max() <= 1, f"maks {np.abs(y - yf).max()}")
check("pengali M0 < 2^16 dan n >= 1", (M0 < (1 << 16)).all() and (n >= 1).all(), f"n dari {n.min()} sampai {n.max()}")

# 4. PWL
xs = np.linspace(-12, 12, 240001)
ref_s = Q.silu(xs)
print("\nGalat maksimum PWL terhadap SiLU (rentang -12..12; ekor kiri=0, ekor kanan=x):")
print("  segmen | seragam | teroptimasi")
res = {}
for ns in (8, 12, 16):
    e_u = np.abs(Q.pwl_eval(xs, list(np.linspace(-8, 8, ns + 1))) - ref_s).max()
    e_o = np.abs(Q.pwl_eval(xs, Q.pwl_preset(ns)) - ref_s).max()
    res[ns] = (e_u, e_o)
    print(f"  {ns:6d} | {e_u:7.4f} | {e_o:7.4f}")
check("PWL teroptimasi lebih akurat daripada seragam", all(o < u for u, o in res.values()))
print("  titik pemisah 8 segmen :", [round(v, 3) for v in Q.pwl_preset(8)])
print("  titik pemisah 12 segmen:", [round(v, 3) for v in Q.pwl_preset(12)])

# 5. concat tanpa penskalaan ulang
g = build_graph(320, 2)
imgs = []
for sd in range(3):
    r = np.random.default_rng(sd)
    imgs.append(np.clip(r.normal(110, 60, (3, 320, 320)), 0, 255).astype(np.uint8))
params = G.random_params(g, 0, imgs)
stats = G.calibrate(g, params, imgs[:2])
ib, sc = G.make_int_backend(g, params, stats, dict(concat="unify"))
bad = 0
for op in g["ops"]:
    if op["op"] == "concat":
        ss = [sc[i] for i in op["inputs"]] + [sc[op["output"]]]
        if max(ss) - min(ss) > 1e-12 * max(ss):
            bad += 1
check("mode 'unify': semua masukan dan keluaran concat memakai skala sama", bad == 0, f"{bad} concat bermasalah")
t = G.run_int(g, ib, imgs[2])
check("INT8 berjalan ujung ke ujung (3 keluaran Detect)", all(k in t for k in g["outputs"]))
print("\n" + ("SEMUA UJI LULUS" if ok_all else "ADA UJI YANG GAGAL"))
sys.exit(0 if ok_all else 1)
