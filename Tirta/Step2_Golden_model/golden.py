# -*- coding: utf-8 -*-
"""
Golden model YOLOv5n: backend float (referensi + kalibrasi) dan backend INT8 (aturan angka hardware).
 
Konsep:
  - graf (yolov5n_graph.py) dijalankan op demi op oleh sebuah backend
  - FloatBackend  : float64, opsional merekam statistik untuk kalibrasi
  - IntBackend    : INT8 (aktivasi per tensor simetris, bobot per channel simetris), requantisasi bilangan bulat
  - Masukan gambar: piksel uint8 apa adanya (skala 1/255, zero-point 0) -> nol padding = piksel 0
 
cfg INT8 (dict):
  act        : 'lut' | 'float' | 'pwl'      (SiLU: tabel / SiLU eksak pada hasil akumulasi / PWL)
  pwl        : jumlah segmen (8/12/16) atau daftar titik pemisah, dipakai bila act='pwl'
  pre_bits   : lebar bit nilai sebelum aktivasi untuk lut/pwl (default 8)
  mbits      : lebar bit pengali requantisasi M0 (default 16)
  concat     : 'unify' (skala disatukan, concat tanpa biaya) | 'rescale' (tiap masukan diskalakan ulang)
  detect_out : 'int8' | 'acc' (keluaran Detect dikuantisasi atau dibiarkan hasil akumulasi)
  det_bits   : lebar bit keluaran Detect bila detect_out='int8' (8 atau 16; default 8)
  det_scale  : 'tensor' (satu skala) | 'channel' (satu skala per channel keluaran Detect; default tensor)
"""
import math
import numpy as np
import qops as Q
 
DEFAULT_CFG = dict(act="lut", pwl=12, pre_bits=8, mbits=16, concat="unify", detect_out="int8",
                   det_bits=8, det_scale="tensor")
 
 
# ============================================================================ parameter
def load_params(npz_path):
    """File .npz dari s2_01_export_fused.py: w0..w59, b0..b59, meta."""
    d = np.load(npz_path, allow_pickle=True)
    n = sum(1 for k in d.files if k.startswith("w") and k[1:].isdigit())
    params = [dict(w=d[f"w{i}"].astype(np.float64), b=d[f"b{i}"].astype(np.float64)) for i in range(n)]
    meta = {k: d[k] for k in d.files if not (k[0] in "wb" and k[1:].isdigit())}
    return params, meta
 
 
def check_params(graph, params):
    convs = [o for o in graph["ops"] if o["op"] == "conv"]
    assert len(convs) == len(params), f"jumlah konvolusi graf {len(convs)} != parameter {len(params)}"
    for o in convs:
        w = params[o["key"]]["w"]
        exp = (o["cout"], o["cin"], o["k"], o["k"])
        assert w.shape == exp, f"konv {o['key']} ({o['name']} L{o['layer']}): bentuk {w.shape} != {exp}"
 
 
def random_params(graph, seed=0, imgs=None):
    """Parameter acak untuk uji kode (LSUV sederhana agar aktivasi tidak meledak/lenyap)."""
    rng = np.random.default_rng(seed)
    params = []
    for o in [o for o in graph["ops"] if o["op"] == "conv"]:
        fan = o["cin"] * o["k"] * o["k"]
        params.append(dict(w=rng.normal(0, 1, (o["cout"], o["cin"], o["k"], o["k"])) * math.sqrt(2.0 / fan),
                           b=rng.normal(0, 0.1, o["cout"])))
    if imgs is not None:
        fb = FloatBackend(params, lsuv=True)
        run_graph(graph, fb, imgs[0].astype(np.float64) / 255.0)
    return params
 
 
# ============================================================================ kalibrasi
class StatRec:
    """Per tensor: persentil ke-pct dari |x| untuk tiap gambar (disampel agar murah)."""
 
    def __init__(self, pct=99.99, seed=0):
        self.pct, self.rng, self.vals = pct, np.random.default_rng(seed), {}
 
    def record(self, name, x):
        a = np.abs(x).ravel()
        if a.size > 300000:
            a = a[self.rng.integers(0, a.size, 300000)]
        self.vals.setdefault(name, []).append(float(np.percentile(a, self.pct)))
 
    def record_ch(self, name, x):
        a = np.abs(x).reshape(x.shape[0], -1)
        self.vals.setdefault(name + ":ch", []).append(np.percentile(a, self.pct, axis=1))
 
    def summary(self, agg="mean"):
        f = np.mean if agg == "mean" else np.max
        out = {}
        for k, v in self.vals.items():
            out[k] = f(np.stack(v), axis=0) if k.endswith(":ch") else float(f(v))
        return out
 
 
# ============================================================================ backend float
class FloatBackend:
    def __init__(self, params, rec=None, lsuv=False):
        self.p, self.rec, self.lsuv = params, rec, lsuv
 
    def exec(self, op, ins):
        t = op["op"]
        if t == "conv":
            P = self.p[op["key"]]
            y = Q.conv2d(ins[0], P["w"], P["b"], op["s"], op["p"])
            if self.lsuv:                                   # hanya untuk parameter acak
                sd = y.std() + 1e-9
                P["w"] /= sd
                P["b"] /= sd
                y = y / sd
            if op["act"]:
                if self.rec:
                    self.rec.record(op["output"] + ":pre", y)
                y = Q.silu(y)
            if self.rec:
                self.rec.record(op["output"], y)
                if not op["act"]:
                    self.rec.record_ch(op["output"], y)
            return y
        if t == "add":
            y = ins[0] + ins[1]
        elif t == "concat":
            y = np.concatenate(ins, axis=0)
        elif t == "upsample":
            y = Q.upsample2(ins[0])
        elif t == "maxpool":
            y = Q.maxpool5(ins[0], -np.inf)
        else:
            raise ValueError(t)
        if self.rec:
            self.rec.record(op["output"], y)
        return y
 
 
def run_graph(graph, backend, x0):
    T = {"img": x0}
    for op in graph["ops"]:
        T[op["output"]] = backend.exec(op, [T[i] for i in op["inputs"]])
    return T
 
 
# ============================================================================ skala
def compute_scales(graph, stats, concat="unify"):
    """stats: nama tensor -> persentil |x|. Hasil: nama -> skala (nilai nyata per langkah INT8)."""
    base = {k: v / 127.0 for k, v in stats.items() if not k.endswith(":ch")}
    base = {k: (v if v > 0 else 1e-8) for k, v in base.items()}
    parent = {}
 
    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
 
    def union(a, b):
        parent[find(a)] = find(b)
 
    for op in graph["ops"]:
        if op["op"] in ("upsample", "maxpool"):
            union(op["inputs"][0], op["output"])
        elif op["op"] == "concat" and concat == "unify":
            for i in op["inputs"]:
                union(i, op["output"])
    groups = {}
    for k in base:
        if k == "img" or k.endswith(":pre"):
            continue
        groups.setdefault(find(k), []).append(k)
    scales = dict(base)
    for members in groups.values():
        g = max(base[m] for m in members if m in base)
        for m in members:
            scales[m] = g
    if concat == "rescale":
        for op in graph["ops"]:
            if op["op"] == "concat":
                scales[op["output"]] = max(scales[i] for i in op["inputs"])
    scales["img"] = 1.0 / 255.0
    return scales
 
 
# ============================================================================ backend INT8
class IntBackend:
    def __init__(self, graph, params, scales, cfg=None, stats=None):
        self.cfg = dict(DEFAULT_CFG, **(cfg or {}))
        stats = stats or {}
        self.sc, self.prep = scales, {}
        c = self.cfg
        pb = c["pre_bits"]
        self.pre_lo, self.pre_hi = -(1 << (pb - 1)), (1 << (pb - 1)) - 1
        self.breaks = None
        if c["act"] == "pwl":
            self.breaks = Q.pwl_preset(c["pwl"]) if isinstance(c["pwl"], int) else list(c["pwl"])
        for op in graph["ops"]:
            if op["op"] != "conv":
                continue
            P = params[op["key"]]
            sx = scales[op["inputs"][0]]
            qw, sw = Q.quantize_weights(P["w"])
            sacc = sx * sw
            bq = np.rint(P["b"] / sacc).astype(np.int64)
            assert np.abs(bq).max() < (1 << 31), "bias INT32 meluap"
            d = dict(qw=qw.astype(np.float64), qw_int=qw, sw=sw, sx=sx, sacc=sacc, bias_q=bq)
            so = scales[op["output"]]
            d["so"] = so
            if op["act"]:
                if c["act"] != "float":
                    spre = scales[op["output"] + ":pre"] * 127.0 / self.pre_hi      # pct / (2^(b-1)-1)
                    d["spre"] = spre
                    d["M0"], d["n"] = Q.fixed_mult(sacc / spre, c["mbits"])
                    if c["act"] == "lut":
                        d["lut"] = Q.build_lut(spre, so, pb)
            elif c["detect_out"] == "int8":
                bits = int(c["det_bits"])
                hi, lo = (1 << (bits - 1)) - 1, -(1 << (bits - 1))
                chk = op["output"] + ":ch"
                if c["det_scale"] == "channel" and chk in stats:
                    so_c = np.maximum(np.asarray(stats[chk], dtype=np.float64), 1e-8) / hi
                else:
                    so_c = np.full(op["cout"], so * 127.0 / hi)
                d["so_det"], d["det_lo"], d["det_hi"] = so_c, lo, hi
                d["M0"], d["n"] = Q.fixed_mult(sacc / so_c, c["mbits"])
            self.prep[op["key"]] = d
 
    # entri/keluaran tensor = (q int64, skala) ; keluaran Detect mode 'acc' = (float, None)
    def exec(self, op, ins):
        t, c = op["op"], self.cfg
        if t == "conv":
            d = self.prep[op["key"]]
            x, sx = ins[0]
            acc = np.rint(Q.conv2d(x.astype(np.float64), d["qw"], None, op["s"], op["p"])).astype(np.int64)
            acc = acc + d["bias_q"][:, None, None]
            so = d["so"]
            if op["act"]:
                if c["act"] == "float":
                    q = np.clip(np.rint(Q.silu(acc * d["sacc"][:, None, None]) / so), -128, 127).astype(np.int64)
                else:
                    qp = Q.requant(acc, d["M0"], d["n"], self.pre_lo, self.pre_hi)
                    if c["act"] == "lut":
                        q = d["lut"][qp - self.pre_lo]
                    else:
                        y = Q.pwl_eval(qp * d["spre"], self.breaks)
                        q = np.clip(np.rint(y / so), -128, 127).astype(np.int64)
                return q, so
            if c["detect_out"] == "int8":
                q = Q.requant(acc, d["M0"], d["n"], d["det_lo"], d["det_hi"])
                return q, d["so_det"][:, None, None]
            return acc * d["sacc"][:, None, None], None
        if t == "add":
            (a, sa), (b, sb) = ins
            so = self.sc[op["output"]]
            return Q.add_q(a, sa, b, sb, so, c["mbits"]), so
        if t == "concat":
            so = self.sc[op["output"]]
            parts = []
            for q, s in ins:
                if abs(s - so) > 1e-12 * max(s, so):
                    assert c["concat"] == "rescale", f"skala concat tidak sama: {s} vs {so} ({op['output']})"
                    q = Q.rescale_q(q, s, so, c["mbits"])
                parts.append(q)
            return np.concatenate(parts, axis=0), so
        if t == "upsample":
            return Q.upsample2(ins[0][0]), ins[0][1]
        if t == "maxpool":
            return Q.maxpool5(ins[0][0], -128), ins[0][1]
        raise ValueError(t)
 
 
def run_int(graph, backend, pixels_u8):
    """pixels_u8: [3,H,W] uint8. Mengembalikan dict nama -> (q, skala)."""
    T = {"img": (pixels_u8.astype(np.int64), 1.0 / 255.0)}
    for op in graph["ops"]:
        T[op["output"]] = backend.exec(op, [T[i] for i in op["inputs"]])
    return T
 
 
def dequant(t):
    q, s = t
    return q.astype(np.float64) * s if s is not None else q
 
 
# ============================================================================ pembangun
def calibrate(graph, params, images_u8, pct=99.99, agg="mean"):
    rec = StatRec(pct)
    fb = FloatBackend(params, rec)
    for im in images_u8:
        run_graph(graph, fb, im.astype(np.float64) / 255.0)
    return rec.summary(agg)
 
 
def make_int_backend(graph, params, stats, cfg=None):
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    scales = compute_scales(graph, stats, cfg["concat"])
    return IntBackend(graph, params, scales, cfg, stats), scales
 