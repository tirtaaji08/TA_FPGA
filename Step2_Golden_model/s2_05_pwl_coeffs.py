#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Langkah 2.8: koefisien PWL bilangan bulat per layer, dicocokkan BIT-EXACT terhadap tabel acuan golden (convXX_pwlref).

  python3 s2_05_pwl_coeffs.py --export-dir int8_export_pwl8 [--frac-bits 0] [--out-dir int8_export_pwl8/pwl]

Masukan : <export-dir>/int8_params.npz  (convXX_pwlref, convXX_spre, convXX_so, pwl_breaks) dari s2_04_export_int8.py
Keluaran: <out-dir>/convXX_thr.mem   9 ambang (qp >= ambang -> wilayah berikutnya), 9 bit komplemen-dua, hex 3 digit
          <out-dir>/convXX_A.mem     10 kemiringan A_r (signed, lebar --a-width bit), hex
          <out-dir>/convXX_C.mem     10 intersep   C_r (signed 32 bit), hex 8 digit
          <out-dir>/pwl_summary.json F, lebar bit, jumlah layer cocok, galat
          <out-dir>/pwl_coeffs.npz   thr, A, C, F per layer (untuk testbench/skrip lain)

Model perangkat keras (qp = nilai pre-aktivasi INT8 bertanda, -128..127):
    r = jumlah ambang thr[j] yang <= qp               (0..9, 9 pembanding)
    q = sat8( (A[r]*qp + C[r] + 2^(F-1)) >>> F )      (satu pengali, satu penjumlah, geser aritmetika)
 wilayah 0 : qp di bawah segmen pertama (SiLU ~ 0)  -> A=0, C=0
 wilayah 1..8 : 8 segmen PWL
 wilayah 9 : ekor kanan (identitas)                 -> A = spre/so, C = 0
"""
import argparse, json, os, sys
import numpy as np
import qops as Q


def thresholds(b, spre, lo=-128, hi=127):
    """T_j terkecil sehingga qp*spre >= b_j (dievaluasi dalam float yang sama dengan golden); ambang terakhir untuk
    qp*spre > b_last. Dijepit ke [lo, hi+1]."""
    qs = np.arange(lo, hi + 1)
    x = qs * spre
    T = [int(np.searchsorted(x >= bj, True)) + lo for bj in b[:-1]]   # x >= bj monoton -> indeks pertama True
    T.append(int(np.searchsorted(x > b[-1], True)) + lo)
    return np.array(T)


def region_of(qp, T):
    return np.searchsorted(T, qp, side="right")


def real_coefs(b, m, c, spre, so):
    nseg = len(m)
    A = np.zeros(nseg + 2)
    C = np.zeros(nseg + 2)
    A[1:nseg + 1] = m * spre / so
    C[1:nseg + 1] = c / so
    A[nseg + 1] = spre / so
    return A, C


def eval_int(qp, T, A, C, F):
    r = region_of(qp, T)
    y = (A[r] * qp + C[r] + (1 << (F - 1))) >> F
    return np.clip(y, -128, 127)


def fit_layer(ref, spre, so, b, m, c, F, dA=3, dC=48):
    qp = np.arange(-128, 128)
    T = thresholds(b, spre)
    Ar, Cr = real_coefs(b, m, c, spre, so)
    A = np.rint(Ar * (1 << F)).astype(np.int64)
    C = np.rint(Cr * (1 << F)).astype(np.int64)
    r = region_of(qp, T)
    plain = int((eval_int(qp, T, A, C, F) != ref).sum())
    half = 1 << (F - 1)
    for k in range(1, len(A)):                      # wilayah 0 tetap (0,0)
        sel = r == k
        if not sel.any():
            A[k], C[k] = 0, 0
            continue
        x, t = qp[sel], ref[sel].astype(np.int64)
        best = None
        for da in range(-dA, dA + 1):
            a = A[k] + da
            for dc in range(-dC, dC + 1):
                cc = C[k] + dc
                y = np.clip((a * x + cc + half) >> F, -128, 127)
                e = int((y != t).sum())
                key = (e, abs(da) + abs(dc) / 16.0)
                if best is None or key < best[0]:
                    best = (key, a, cc)
                if e == 0 and abs(da) + abs(dc) == 0:
                    break
        A[k], C[k] = best[1], best[2]
    fitted = int((eval_int(qp, T, A, C, F) != ref).sum())
    return T, A, C, plain, fitted


def hexs(arr, width):
    mask = (1 << (4 * width)) - 1
    return "\n".join(("{:0%dX}" % width).format(int(v) & mask) for v in np.asarray(arr).ravel()) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--frac-bits", type=int, default=0, help="F; 0 = cari F terkecil yang membuat semua layer cocok")
    ap.add_argument("--fmin", type=int, default=8)
    ap.add_argument("--fmax", type=int, default=18)
    a = ap.parse_args()
    out = a.out_dir or os.path.join(a.export_dir, "pwl")
    os.makedirs(out, exist_ok=True)
    d = np.load(os.path.join(a.export_dir, "int8_params.npz"))
    keys = sorted(k[:-7] for k in d.files if k.endswith("_pwlref"))
    if not keys:
        sys.exit("tidak ada convXX_pwlref di int8_params.npz (export bukan act=pwl?)")
    if d["pwl_breaks"].size < 2:
        sys.exit("pwl_breaks kosong")
    b, m, c = Q.pwl_params(d["pwl_breaks"])
    Fs = [a.frac_bits] if a.frac_bits else list(range(a.fmin, a.fmax + 1))
    chosen = None
    for F in Fs:
        res, bad = {}, 0
        for pre in keys:
            ref = d[pre + "_pwlref"].astype(np.int64)
            T, A, C, plain, fitted = fit_layer(ref, float(d[pre + "_spre"]), float(d[pre + "_so"]), b, m, c, F)
            res[pre] = (T, A, C, plain, fitted)
            bad += fitted
        nex = sum(v[4] == 0 for v in res.values())
        print(f"F={F:2d}: layer cocok persis {nex}/{len(keys)}, total entri berbeda setelah fit {bad}, "
              f"tanpa fit {sum(v[3] for v in res.values())}")
        if bad == 0:
            chosen = (F, res)
            break
        chosen = (F, res)
    F, res = chosen
    amax = max(int(np.abs(v[1]).max()) for v in res.values())
    cmax = max(int(np.abs(v[2]).max()) for v in res.values())
    aw = int(amax).bit_length() + 1
    cw = int(cmax).bit_length() + 1
    aw_hex = (aw + 3) // 4
    for pre, (T, A, C, _, _) in res.items():
        open(f"{out}/{pre}_thr.mem", "w").write(hexs(T, 3))
        open(f"{out}/{pre}_A.mem", "w").write(hexs(A, aw_hex))
        open(f"{out}/{pre}_C.mem", "w").write(hexs(C, 8))
    np.savez_compressed(f"{out}/pwl_coeffs.npz", F=F, **{f"{p}_{n}": v[i] for p, v in res.items()
                                                       for n, i in (("thr", 0), ("A", 1), ("C", 2))})
    summ = dict(frac_bits=F, a_bits_signed=aw, c_bits_signed=cw, layers=len(keys),
                layers_exact=int(sum(v[4] == 0 for v in res.values())),
                entries_mismatch=int(sum(v[4] for v in res.values())),
                max_abs_A=amax, max_abs_C=cmax, segments=len(m), breaks=[float(v) for v in b])
    json.dump(summ, open(f"{out}/pwl_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "breaks"}, indent=1))
    print(f"[tersimpan] {out}/")
    if summ["entries_mismatch"]:
        print("[peringatan] masih ada entri berbeda; naikkan --fmax atau periksa layer terkait", file=sys.stderr)


if __name__ == "__main__":
    main()
