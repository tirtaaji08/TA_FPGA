#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Langkah 1 TA (Mahasiswa C): hitung dulu, belum RTL.

Isi:
  1. Daftar semua operasi YOLOv5n (v6.x/v7 yaml): CONV, ADD, CONCAT, UPSAMPLE, MAXPOOL
  2. Beban hitung (MAC) per mode konvolusi: 6x6 s2, 3x3 s2, 3x3 s1, 1x1, 1x1 Detect
  3. Estimasi clock FDCA (Lee et al., 2024) untuk 1/2/4 unit FDCA + estimasi FPS
  4. Kebutuhan memori: weight, peta fitur terbesar, tensor skip-connection, puncak memori aktif
  5. Opsi --compare untuk mencocokkan struktur ini dengan model buatanmu sendiri

Hanya memakai pustaka standar Python (tanpa PyTorch).

Contoh:
  python3 yolov5n_step1.py --imgsz 320 --nc 2
  python3 yolov5n_step1.py --imgsz 320 --nc 2 --compare my_model_convs.csv

PENTING: semua angka clock/FPS adalah ESTIMASI dari model sederhana dengan asumsi yang
tercetak di laporan. Ubah asumsi lewat argumen, lalu bandingkan dengan hasil simulasi RTL nanti.
"""
import argparse
import csv
import math
import sys

# --------------------------------------------------------------------------------------
# 1. Membangun daftar operasi YOLOv5n
# --------------------------------------------------------------------------------------

def make_div(x, d=8):
    return int(math.ceil(x / d) * d)


def mode_of(k, s, name):
    if name.startswith("Detect"):
        return "1x1 (Detect)"
    if k == 6:
        return "6x6 s2"
    if k == 3 and s == 2:
        return "3x3 s2"
    if k == 3:
        return "3x3 s1"
    return "1x1"


def build(imgsz, nc, gw=0.25, gd=0.33):
    """Kembalikan (ops, fm, inputs).
    ops    : daftar operasi sesuai urutan eksekusi
    fm     : layer -> (channel, tinggi, lebar) keluaran layer
    inputs : layer -> daftar layer produsen masukan (-1 = gambar)
    """
    ops = []
    fm = {}

    def ch(c):
        return make_div(c * gw, 8)

    def reps(n):
        return max(round(n * gd), 1)

    def conv(L, name, cin, cout, k, s, h, w, p=None, act=True, bn=True):
        if p is None:
            p = k // 2
        ho = (h + 2 * p - k) // s + 1
        wo = (w + 2 * p - k) // s + 1
        macs = ho * wo * cout * cin * k * k
        wcount = cout * cin * k * k
        ops.append(dict(
            layer=L, name=name, type="CONV", mode=mode_of(k, s, name),
            cin=cin, cout=cout, k=k, s=s, hin=h, win=w, hout=ho, wout=wo,
            act=act, bn=bn, macs=macs,
            params_fused=wcount + cout,
            params_unfused=wcount + (2 * cout if bn else cout),
            wbytes=wcount + 4 * cout,          # weight INT8 + bias INT32
            in_bytes=cin * h * w, out_bytes=cout * ho * wo,
        ))
        return ho, wo

    def ew(L, name, typ, c, h, w, ho=None, wo=None, k=0):
        ho = h if ho is None else ho
        wo = w if wo is None else wo
        if typ == "ADD":
            inb, outb = 2 * c * h * w, c * h * w
        elif typ == "CONCAT":
            inb, outb = 0, 0                   # nol biaya: cukup atur alamat tulis
        else:                                  # MAXPOOL, UPSAMPLE
            inb, outb = c * h * w, c * ho * wo
        ops.append(dict(
            layer=L, name=name, type=typ, mode=typ, cin=c, cout=c, k=k, s=1,
            hin=h, win=w, hout=ho, wout=wo, act=False, bn=False, macs=0,
            params_fused=0, params_unfused=0, wbytes=0, in_bytes=inb, out_bytes=outb))

    def c3(L, cin, cout, n, shortcut, h, w):
        c_ = cout // 2
        conv(L, "C3.cv1", cin, c_, 1, 1, h, w)
        for i in range(n):
            conv(L, f"C3.m{i}.cv1", c_, c_, 1, 1, h, w)
            conv(L, f"C3.m{i}.cv2", c_, c_, 3, 1, h, w)
            if shortcut:
                ew(L, f"C3.m{i}.add", "ADD", c_, h, w)
        conv(L, "C3.cv2", cin, c_, 1, 1, h, w)
        ew(L, "C3.concat", "CONCAT", 2 * c_, h, w)
        conv(L, "C3.cv3", 2 * c_, cout, 1, 1, h, w)

    def sppf(L, cin, cout, h, w):
        c_ = cin // 2
        conv(L, "SPPF.cv1", cin, c_, 1, 1, h, w)
        for i in range(3):
            ew(L, f"SPPF.maxpool{i}", "MAXPOOL", c_, h, w, k=5)
        ew(L, "SPPF.concat", "CONCAT", 4 * c_, h, w)
        conv(L, "SPPF.cv2", 4 * c_, cout, 1, 1, h, w)

    S = imgsz
    # ---- backbone ----
    h, w = conv(0, "Conv", 3, ch(64), 6, 2, S, S, p=2);            fm[0] = (ch(64), h, w)
    h, w = conv(1, "Conv", ch(64), ch(128), 3, 2, h, w);           fm[1] = (ch(128), h, w)
    c3(2, ch(128), ch(128), reps(3), True, h, w);                  fm[2] = (ch(128), h, w)
    h, w = conv(3, "Conv", ch(128), ch(256), 3, 2, h, w);          fm[3] = (ch(256), h, w)
    c3(4, ch(256), ch(256), reps(6), True, h, w);                  fm[4] = (ch(256), h, w)
    h, w = conv(5, "Conv", ch(256), ch(512), 3, 2, h, w);          fm[5] = (ch(512), h, w)
    c3(6, ch(512), ch(512), reps(9), True, h, w);                  fm[6] = (ch(512), h, w)
    h, w = conv(7, "Conv", ch(512), ch(1024), 3, 2, h, w);         fm[7] = (ch(1024), h, w)
    c3(8, ch(1024), ch(1024), reps(3), True, h, w);                fm[8] = (ch(1024), h, w)
    sppf(9, ch(1024), ch(1024), h, w);                             fm[9] = (ch(1024), h, w)
    # ---- head ----
    h, w = conv(10, "Conv", ch(1024), ch(512), 1, 1, h, w);        fm[10] = (ch(512), h, w)
    ew(11, "Upsample", "UPSAMPLE", ch(512), h, w, ho=2 * h, wo=2 * w)
    h, w = 2 * h, 2 * w;                                           fm[11] = (ch(512), h, w)
    ew(12, "Concat", "CONCAT", ch(512) + ch(512), h, w);           fm[12] = (ch(1024), h, w)
    c3(13, ch(1024), ch(512), reps(3), False, h, w);               fm[13] = (ch(512), h, w)
    h, w = conv(14, "Conv", ch(512), ch(256), 1, 1, h, w);         fm[14] = (ch(256), h, w)
    ew(15, "Upsample", "UPSAMPLE", ch(256), h, w, ho=2 * h, wo=2 * w)
    h, w = 2 * h, 2 * w;                                           fm[15] = (ch(256), h, w)
    ew(16, "Concat", "CONCAT", ch(256) + ch(256), h, w);           fm[16] = (ch(512), h, w)
    c3(17, ch(512), ch(256), reps(3), False, h, w);                fm[17] = (ch(256), h, w)
    h17, w17 = h, w
    h, w = conv(18, "Conv", ch(256), ch(256), 3, 2, h, w);         fm[18] = (ch(256), h, w)
    ew(19, "Concat", "CONCAT", ch(256) + ch(256), h, w);           fm[19] = (ch(512), h, w)
    c3(20, ch(512), ch(512), reps(3), False, h, w);                fm[20] = (ch(512), h, w)
    h20, w20 = h, w
    h, w = conv(21, "Conv", ch(512), ch(512), 3, 2, h, w);         fm[21] = (ch(512), h, w)
    ew(22, "Concat", "CONCAT", ch(512) + ch(512), h, w);           fm[22] = (ch(1024), h, w)
    c3(23, ch(1024), ch(1024), reps(3), False, h, w);              fm[23] = (ch(1024), h, w)
    h23, w23 = h, w
    # ---- Detect: 3 konv 1x1 polos (tanpa BN, tanpa aktivasi) ----
    no = 3 * (nc + 5)
    conv(24, "Detect.m0", ch(256), no, 1, 1, h17, w17, act=False, bn=False)
    conv(24, "Detect.m1", ch(512), no, 1, 1, h20, w20, act=False, bn=False)
    conv(24, "Detect.m2", ch(1024), no, 1, 1, h23, w23, act=False, bn=False)
    fm[24] = (no, h17, w17)  # keluaran terbesar (P3); dua lainnya lebih kecil

    inputs = {0: [-1], 1: [0], 2: [1], 3: [2], 4: [3], 5: [4], 6: [5], 7: [6], 8: [7],
              9: [8], 10: [9], 11: [10], 12: [11, 6], 13: [12], 14: [13], 15: [14],
              16: [15, 4], 17: [16], 18: [17], 19: [18, 14], 20: [19], 21: [20],
              22: [21, 10], 23: [22], 24: [17, 20, 23]}
    return ops, fm, inputs


# --------------------------------------------------------------------------------------
# 2. Model clock FDCA (Lee et al., 2024) + model memori
# --------------------------------------------------------------------------------------

def estimate(ops, n_fdca, f_mhz, a, k1=1.0, overhead=None):
    """Estimasi per operasi. Satu FDCA = 4 channel masukan x 8 channel keluaran, 288 PE.
    Asumsi inti (dari Tabel 2 & Section 4 paper Lee):
      - tiap KU menghasilkan 1 piksel keluaran per clock (stride 1 dan stride 2, 1x1)
      - satu 'putaran' memproses P_in channel masukan x 8 filter keluaran
      - waktu putaran = Hout*Wout + overhead
      - 6x6 dipecah jadi 4 sub-kernel 3x3 paralel (butuh 4*Cin slot channel masukan)
    """
    P_in, P_out = 4 * n_fdca, 8
    PE = 288 * n_fdca
    ovh = a.overhead if overhead is None else overhead
    f = f_mhz * 1e6
    ddr = a.ddr_gbps * 1e9
    rows = []
    for op in ops:
        r = dict(op)
        if op["type"] == "CONV":
            cin_eff = 4 * op["cin"] if op["k"] == 6 else op["cin"]
            pi = math.ceil(cin_eff / P_in)
            po = math.ceil(op["cout"] / P_out)
            pix = op["hout"] * op["wout"]
            cyc = pi * po * (pix + ovh)
            if op["k"] == 1 and k1 != 1.0:
                cyc = math.ceil(cyc / k1)   # hipotetis: mode 1x1 memakai k1 kali lebih banyak PE
            r["passes"] = pi * po
            r["cycles"] = cyc
            r["util"] = op["macs"] / (cyc * PE)
            traffic_best = op["wbytes"] + op["in_bytes"] + op["out_bytes"]
            traffic_worst = op["wbytes"] + op["in_bytes"] * po + op["out_bytes"]
        else:
            elems = op["out_bytes"]
            cyc = math.ceil(elems / a.ew_lanes) if op["type"] != "CONCAT" else 0
            r["passes"] = 0
            r["cycles"] = cyc
            r["util"] = 0.0
            traffic_best = traffic_worst = op["in_bytes"] + op["out_bytes"]
        comp_s = r["cycles"] / f
        r["t_compute"] = comp_s
        r["t_opt"] = max(comp_s, traffic_best / ddr)       # reuse terbaik + tumpang-tindih sempurna
        r["t_pes"] = comp_s + traffic_worst / ddr          # baca ulang tiap putaran + tanpa tumpang-tindih
        r["traffic_best"] = traffic_best
        r["traffic_worst"] = traffic_worst
        rows.append(r)
    return rows, PE


def summarize_modes(rows, PE):
    out = {}
    tot_macs = sum(r["macs"] for r in rows)
    tot_cyc = sum(r["cycles"] for r in rows if r["type"] == "CONV")
    for r in rows:
        if r["type"] != "CONV":
            continue
        m = out.setdefault(r["mode"], dict(n=0, macs=0, cycles=0))
        m["n"] += 1
        m["macs"] += r["macs"]
        m["cycles"] += r["cycles"]
    for m in out.values():
        m["mac_share"] = m["macs"] / tot_macs
        m["cyc_share"] = m["cycles"] / tot_cyc
        m["util"] = m["macs"] / (m["cycles"] * PE)
    return out, tot_macs, tot_cyc


def memory_analysis(ops, fm, inputs, imgsz):
    """Analisis tingkat-layer (belum menghitung temporer di dalam blok C3)."""
    size = {-1: 3 * imgsz * imgsz}
    for L, (c, h, w) in fm.items():
        if L == 24:
            continue
        size[L] = c * h * w
    last_use = {}
    for L, srcs in inputs.items():
        for s in srcs:
            last_use[s] = max(last_use.get(s, -1), L)
    long_lived = []
    for p, lu in sorted(last_use.items()):
        if p >= 0 and p < 24 and lu - p >= 2:
            long_lived.append((p, lu, size[p]))
    # puncak memori aktif: tensor hidup + keluaran layer yang sedang berjalan
    detect_out = sum(o["out_bytes"] for o in ops if o["layer"] == 24)
    peak, peak_L = 0, -1
    for t in range(0, 25):
        live = 0
        for p, lu in last_use.items():
            if p < t and lu >= t:
                live += size[p]
        outb = size[t] if t < 24 else detect_out
        total = live + outb
        if total > peak:
            peak, peak_L = total, t
    return size, long_lived, peak, peak_L


# --------------------------------------------------------------------------------------
# 3. Laporan
# --------------------------------------------------------------------------------------

def kb(x):
    return f"{x / 1024:.1f} KB"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--nc", type=int, default=2, help="jumlah kelas model")
    ap.add_argument("--n-fdca", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--freq", type=float, nargs="+", default=[200, 250, 300], help="MHz")
    ap.add_argument("--overhead", type=int, default=32, help="clock overhead (isi/kosongkan pipeline) per putaran")
    ap.add_argument("--ddr-gbps", type=float, default=3.0, help="bandwidth DDR efektif yang tersedia untuk akselerator (GB/s)")
    ap.add_argument("--ew-lanes", type=int, default=16, help="elemen per clock untuk ADD/UPSAMPLE/MAXPOOL")
    ap.add_argument("--report-freq", type=float, default=200, help="frekuensi untuk tabel per-layer")
    ap.add_argument("--report-n", type=int, default=2, help="jumlah FDCA untuk tabel per-layer")
    ap.add_argument("--csv", default="conv_ops.csv", help="keluaran daftar operasi")
    ap.add_argument("--layer-csv", default="layer_estimate.csv", help="keluaran estimasi per operasi")
    ap.add_argument("--report", default="step1_report.md")
    ap.add_argument("--compare", default=None, help="CSV hasil dump model-mu (lihat dump_convs_torch.py)")
    a = ap.parse_args()

    out = []

    def P(s=""):
        out.append(s)
        print(s)

    ops, fm, inputs = build(a.imgsz, a.nc)
    convs = [o for o in ops if o["type"] == "CONV"]

    # ---------- sanity check terhadap angka publik YOLOv5n ----------
    ref_ops, _, _ = build(640, 80)
    ref_c = [o for o in ref_ops if o["type"] == "CONV"]
    ref_macs = sum(o["macs"] for o in ref_c)
    P("# Langkah 1 - laporan beban YOLOv5n dan estimasi FDCA")
    P()
    P(f"Konfigurasi model: input {a.imgsz}x{a.imgsz}, nc = {a.nc} -> channel Detect = {3 * (a.nc + 5)}")
    P()
    P("## 0. Uji kewarasan struktur (YOLOv5n 640x640, nc=80)")
    P(f"- Jumlah konvolusi: {len(ref_c)}")
    P(f"- Total MAC: {ref_macs / 1e9:.3f} G  (= {2 * ref_macs / 1e9:.2f} GFLOPs)")
    P(f"- Parameter (BN dilebur): {sum(o['params_fused'] for o in ref_c):,}")
    P(f"- Parameter (BN belum dilebur): {sum(o['params_unfused'] for o in ref_c):,}")
    P("- Pembanding dari ingatanku atas keluaran Ultralytics: sekitar 4.5 GFLOPs, 1,867,405 parameter (dilebur) "
      "dan 1,872,157 (belum dilebur). Kalau angka di atas dekat, struktur di skrip ini sesuai yolov5n.yaml. "
      "Cocokkan tetap dengan modelmu lewat --compare.")
    P()

    # ---------- beban per mode ----------
    P(f"## 1. Beban hitung model-mu ({a.imgsz}x{a.imgsz}, nc={a.nc})")
    tot = sum(o["macs"] for o in convs)
    P(f"- Konvolusi: {len(convs)} buah; total {tot / 1e6:.1f} juta MAC ({2 * tot / 1e9:.2f} GFLOPs)")
    P(f"- Parameter (INT8 + bias INT32): {sum(o['wbytes'] for o in convs) / 1024:.0f} KB weight+bias")
    adds = sum(1 for o in ops if o["type"] == "ADD")
    cats = sum(1 for o in ops if o["type"] == "CONCAT")
    ups = sum(1 for o in ops if o["type"] == "UPSAMPLE")
    mps = sum(1 for o in ops if o["type"] == "MAXPOOL")
    P(f"- Operasi pendamping: ADD {adds}, CONCAT {cats} (tanpa komputasi), UPSAMPLE {ups}, MAXPOOL {mps}")
    P(f"- Total operasi urut (tanpa CONCAT): {len(convs) + adds + ups + mps}")
    P()
    modes = ["6x6 s2", "3x3 s2", "3x3 s1", "1x1", "1x1 (Detect)"]
    P("| Mode | Jumlah | MAC (juta) | Porsi MAC |")
    P("|---|---|---|---|")
    for m in modes:
        sel = [o for o in convs if o["mode"] == m]
        mm = sum(o["macs"] for o in sel)
        P(f"| {m} | {len(sel)} | {mm / 1e6:.1f} | {100 * mm / tot:.1f}% |")
    one = sum(o["macs"] for o in convs if o["mode"].startswith("1x1"))
    P(f"\nTotal semua 1x1 (termasuk Detect): {100 * one / tot:.1f}% dari beban hitung.")
    P()

    # ---------- estimasi FDCA ----------
    P("## 2. Estimasi FDCA (Lee et al.) di KV260")
    P()
    P("Asumsi (ubah lewat argumen CLI):")
    P(f"- 1 FDCA = 4 channel masukan x 8 channel keluaran = 32 KU = 288 PE; n FDCA = n x 288 PE")
    P(f"- Tiap KU menghasilkan 1 piksel keluaran/clock; overhead {a.overhead} clock per putaran")
    P(f"- Bandwidth DDR efektif untuk akselerator: {a.ddr_gbps} GB/s (ASUMSI: ukur di board; kamera/monitor memakai DDR yang sama)")
    P(f"- ADD/UPSAMPLE/MAXPOOL: {a.ew_lanes} elemen/clock; CONCAT tidak makan waktu")
    P("- Batas atas (opt): input dibaca sekali, memori dan komputasi tumpang-tindih sempurna")
    P("- Batas bawah (pes): input dibaca ulang tiap putaran filter keluaran, tanpa tumpang-tindih")
    P("- Belum termasuk waktu PS: pra-pemrosesan, decode/NMS, gambar kotak, tampilan")
    P("- Kesesuaian resource KV260 (sekitar 1.248 DSP): dugaan 1-2 DSP per PE (paper Lee: 2.304 DSP untuk 1.152 PE)")
    P()
    P("| FDCA | PE | DSP (1/PE - 2/PE) | f (MHz) | FPS hanya-komputasi | FPS opt | FPS pes | utilisasi konv |")
    P("|---|---|---|---|---|---|---|---|")
    detail = {}
    for n in a.n_fdca:
        for f in a.freq:
            rows, PE = estimate(ops, n, f, a)
            t_c = sum(r["t_compute"] for r in rows)
            t_o = sum(r["t_opt"] for r in rows)
            t_p = sum(r["t_pes"] for r in rows)
            conv_cyc = sum(r["cycles"] for r in rows if r["type"] == "CONV")
            util = tot / (conv_cyc * PE)
            P(f"| {n} | {PE} | {PE} - {2 * PE} | {f:.0f} | {1 / t_c:.0f} | {1 / t_o:.0f} | {1 / t_p:.0f} | {100 * util:.0f}% |")
            detail[(n, f)] = rows
    P()

    key = (a.report_n, a.report_freq)
    if key in detail:
        rows, PE = detail[key], 288 * a.report_n
    else:
        rows, PE = estimate(ops, a.report_n, a.report_freq, a)
    ms, tm, tc = summarize_modes(rows, PE)
    P(f"### Ringkasan per mode ({a.report_n} FDCA, {a.report_freq:.0f} MHz)")
    P()
    P("| Mode | Porsi MAC | Porsi waktu komputasi | Utilisasi PE |")
    P("|---|---|---|---|")
    for m in modes:
        if m in ms:
            x = ms[m]
            P(f"| {m} | {100 * x['mac_share']:.1f}% | {100 * x['cyc_share']:.1f}% | {100 * x['util']:.0f}% |")
    P()
    P(f"### Layer paling lama ({a.report_n} FDCA, {a.report_freq:.0f} MHz, model optimis)")
    P()
    P("| Layer | Operasi | Mode | Cin->Cout | Keluaran | Clock | Utilisasi | Terikat |")
    P("|---|---|---|---|---|---|---|---|")
    top = sorted([r for r in rows if r["type"] == "CONV"], key=lambda r: -r["t_opt"])[:8]
    for r in top:
        bound = "memori" if r["t_opt"] > r["t_compute"] * 1.0001 else "komputasi"
        P(f"| L{r['layer']} | {r['name']} | {r['mode']} | {r['cin']}->{r['cout']} | {r['hout']}x{r['wout']} | "
          f"{r['cycles']:,} | {100 * r['util']:.0f}% | {bound} |")
    mem_bound = sum(1 for r in rows if r["type"] == "CONV" and r["t_opt"] > r["t_compute"] * 1.0001)
    P(f"\nKonvolusi yang terikat memori (model optimis): {mem_bound} dari {len(convs)}.")
    P()

    # ---------- sensitivitas ----------
    P("### Sensitivitas (model optimis, FPS hanya-komputasi / FPS opt)")
    P()
    P(f"Konfigurasi: {a.report_n} FDCA, {a.report_freq:.0f} MHz.")
    P()
    P("| Skenario | FPS hanya-komputasi | FPS opt |")
    P("|---|---|---|")
    def fps_pair(k1=1.0, ovh=None):
        rr, _ = estimate(ops, a.report_n, a.report_freq, a, k1=k1, overhead=ovh)
        return 1 / sum(r["t_compute"] for r in rr), 1 / sum(r["t_opt"] for r in rr)
    for ovh in (0, a.overhead, 128):
        x, y = fps_pair(ovh=ovh)
        P(f"| overhead {ovh} clock/putaran | {x:.0f} | {y:.0f} |")
    for k1 in (1.0, 3.0, 9.0):
        x, y = fps_pair(k1=k1)
        lab = {1.0: "mode 1x1 apa adanya di paper (1/9 PE)", 3.0: "1x1 hipotetis 3x lebih cepat (3 baris PE)",
               9.0: "1x1 hipotetis 9x lebih cepat (semua PE, batas atas)"}[k1]
        P(f"| {lab} | {x:.0f} | {y:.0f} |")
    P()

    # ---------- memori ----------
    P("## 3. Kebutuhan memori")
    size, long_lived, peak, peak_L = memory_analysis(ops, fm, inputs, a.imgsz)
    P()
    P(f"- Weight + bias seluruh model: {sum(o['wbytes'] for o in convs) / 1024:.0f} KB (dibaca sekali per frame)")
    big_w = sorted(convs, key=lambda o: -o["wbytes"])[:3]
    P("- Weight layer terbesar: " + "; ".join(f"L{o['layer']} {o['name']} {kb(o['wbytes'])}" for o in big_w))
    big_a = sorted([o for o in convs], key=lambda o: -max(o["in_bytes"], o["out_bytes"]))[:3]
    P("- Peta fitur terbesar (INT8): " + "; ".join(
        f"L{o['layer']} {o['name']} masuk {kb(o['in_bytes'])} / keluar {kb(o['out_bytes'])}" for o in big_a))
    P(f"- Puncak memori aktif tingkat-layer: {kb(peak)} (di layer {peak_L}; belum menghitung temporer di dalam blok C3)")
    P()
    P("Tensor yang harus ditahan lama (dipakai lagi minimal 2 layer kemudian):")
    P()
    P("| Dari layer | Dipakai terakhir di | Ukuran | Catatan |")
    P("|---|---|---|---|")
    tot_skip = 0
    for p, lu, sz in long_lived:
        note = "skip ke neck" if lu < 24 else "juga dipakai Detect"
        P(f"| L{p} | {'L' + str(lu) if lu < 24 else 'Detect'} | {kb(sz)} | {note} |")
        tot_skip += sz
    P(f"\nJumlah tensor tahan-lama: {kb(tot_skip)}. "
      "Konv Detect boleh dijalankan segera setelah tensor masukannya jadi (urutan descriptor bebas selama DAG terpenuhi).")
    P()

    # ---------- bandingkan dengan model sendiri ----------
    if a.compare:
        P("## 4. Perbandingan dengan model buatanmu")
        mine = []
        with open(a.compare, newline="") as fh:
            rd = csv.DictReader(fh)
            for row in rd:
                if "type" in row and row["type"] != "CONV":
                    continue
                mine.append(tuple(int(row[c]) for c in ("cin", "cout", "k", "stride" if "stride" in row else "s", "hout", "wout")))
        ref = [(o["cin"], o["cout"], o["k"], o["s"], o["hout"], o["wout"]) for o in convs]
        P(f"- Konvolusi di model-mu: {len(mine)}; di skrip ini: {len(ref)}")
        diffs = [(i, x, y) for i, (x, y) in enumerate(zip(mine, ref)) if x != y]
        if len(mine) == len(ref) and not diffs:
            P("- HASIL: struktur konvolusi SAMA PERSIS (cin, cout, k, stride, ukuran keluaran).")
        else:
            P(f"- HASIL: ada {len(diffs)} perbedaan (menampilkan maksimal 10) - format (cin,cout,k,s,hout,wout):")
            for i, x, y in diffs[:10]:
                P(f"  - konv ke-{i}: model-mu {x} vs skrip {y}")
            P("  Jika berbeda, kemungkinan versi yaml/ukuran model berbeda: hitungan di atas perlu disesuaikan.")
        P()

    # ---------- tulis berkas ----------
    keys = ["layer", "name", "type", "mode", "cin", "cout", "k", "s", "hin", "win", "hout", "wout",
            "act", "bn", "macs", "params_fused", "wbytes", "in_bytes", "out_bytes"]
    with open(a.csv, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow([k if k != "s" else "stride" for k in keys])
        for o in ops:
            wr.writerow([o[k] for k in keys])
    with open(a.layer_csv, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["layer", "name", "type", "mode", "cin", "cout", "hout", "wout", "macs", "passes",
                     "cycles", "util", "t_compute_us", "t_opt_us", "t_pes_us", "traffic_best_KB", "traffic_worst_KB"])
        for r in rows:
            wr.writerow([r["layer"], r["name"], r["type"], r["mode"], r["cin"], r["cout"], r["hout"], r["wout"],
                         r["macs"], r["passes"], r["cycles"], f"{r['util']:.3f}",
                         f"{r['t_compute'] * 1e6:.1f}", f"{r['t_opt'] * 1e6:.1f}", f"{r['t_pes'] * 1e6:.1f}",
                         f"{r['traffic_best'] / 1024:.1f}", f"{r['traffic_worst'] / 1024:.1f}"])
    with open(a.report, "w") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"\n[tersimpan] {a.csv}, {a.layer_csv}, {a.report}", file=sys.stderr)


if __name__ == "__main__":
    main()
