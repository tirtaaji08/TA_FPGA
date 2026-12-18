# -*- coding: utf-8 -*-
"""
Graf dataflow YOLOv5n (v6.x/v7 yaml) dengan nama tensor eksplisit.
Urutan operasi = urutan eksekusi = urutan konvolusi di conv_ops.csv (langkah 1) dan di dump PyTorch.

Setiap op: dict(op, layer, name, inputs=[nama tensor], output=nama tensor, ...)
  op = 'conv'     : key (0..59), cin, cout, k, s, p, act (SiLU ya/tidak)
       'add'      : dua masukan, tanpa aktivasi
       'concat'   : urutan masukan = urutan channel
       'upsample' : nearest x2
       'maxpool'  : 5x5 stride 1 pad 2
"""
import math


def make_div(x, d=8):
    return int(math.ceil(x / d) * d)


def build_graph(imgsz=320, nc=2, gw=0.25, gd=0.33):
    ops = []
    shape = {"img": (3, imgsz, imgsz)}
    state = {"key": 0}

    def ch(c):
        return make_div(c * gw, 8)

    def reps(n):
        return max(round(n * gd), 1)

    def conv(L, name, src, dst, cout, k, s, act=True):
        cin, h, w = shape[src]
        p = 2 if k == 6 else k // 2
        ho = (h + 2 * p - k) // s + 1
        wo = (w + 2 * p - k) // s + 1
        ops.append(dict(op="conv", layer=L, name=name, key=state["key"], inputs=[src], output=dst,
                        cin=cin, cout=cout, k=k, s=s, p=p, act=act, hout=ho, wout=wo))
        state["key"] += 1
        shape[dst] = (cout, ho, wo)

    def add(L, name, a, b, dst):
        ops.append(dict(op="add", layer=L, name=name, inputs=[a, b], output=dst))
        shape[dst] = shape[a]

    def concat(L, name, srcs, dst):
        c = sum(shape[x][0] for x in srcs)
        ops.append(dict(op="concat", layer=L, name=name, inputs=list(srcs), output=dst))
        shape[dst] = (c,) + shape[srcs[0]][1:]

    def upsample(L, name, src, dst):
        c, h, w = shape[src]
        ops.append(dict(op="upsample", layer=L, name=name, inputs=[src], output=dst))
        shape[dst] = (c, 2 * h, 2 * w)

    def maxpool(L, name, src, dst):
        ops.append(dict(op="maxpool", layer=L, name=name, inputs=[src], output=dst))
        shape[dst] = shape[src]

    def c3(L, src, cout, n, shortcut):
        cin = shape[src][0]
        c_ = cout // 2
        a = f"L{L}.cv1"
        conv(L, "C3.cv1", src, a, c_, 1, 1)
        for i in range(n):
            t = f"L{L}.m{i}.cv1"
            u = f"L{L}.m{i}.cv2"
            conv(L, f"C3.m{i}.cv1", a, t, c_, 1, 1)
            conv(L, f"C3.m{i}.cv2", t, u, c_, 3, 1)
            if shortcut and cin >= 0:      # Bottleneck: add = shortcut and c1 == c2 (selalu benar di sini: c_ == c_)
                nxt = f"L{L}.m{i}.add"
                add(L, f"C3.m{i}.add", a, u, nxt)
                a = nxt
            else:
                a = u
        b = f"L{L}.cv2"
        conv(L, "C3.cv2", src, b, c_, 1, 1)
        cat = f"L{L}.cat"
        concat(L, "C3.concat", [a, b], cat)
        conv(L, "C3.cv3", cat, f"L{L}", cout, 1, 1)

    def sppf(L, src, cout):
        cin = shape[src][0]
        c_ = cin // 2
        x1 = f"L{L}.cv1"
        conv(L, "SPPF.cv1", src, x1, c_, 1, 1)
        prev = x1
        mp = []
        for i in range(3):
            nm = f"L{L}.mp{i}"
            maxpool(L, f"SPPF.maxpool{i}", prev, nm)
            mp.append(nm)
            prev = nm
        cat = f"L{L}.cat"
        concat(L, "SPPF.concat", [x1] + mp, cat)
        conv(L, "SPPF.cv2", cat, f"L{L}", cout, 1, 1)

    # backbone
    conv(0, "Conv", "img", "L0", ch(64), 6, 2)
    conv(1, "Conv", "L0", "L1", ch(128), 3, 2)
    c3(2, "L1", ch(128), reps(3), True)
    conv(3, "Conv", "L2", "L3", ch(256), 3, 2)
    c3(4, "L3", ch(256), reps(6), True)
    conv(5, "Conv", "L4", "L5", ch(512), 3, 2)
    c3(6, "L5", ch(512), reps(9), True)
    conv(7, "Conv", "L6", "L7", ch(1024), 3, 2)
    c3(8, "L7", ch(1024), reps(3), True)
    sppf(9, "L8", ch(1024))
    # head
    conv(10, "Conv", "L9", "L10", ch(512), 1, 1)
    upsample(11, "Upsample", "L10", "L11")
    concat(12, "Concat", ["L11", "L6"], "L12")
    c3(13, "L12", ch(512), reps(3), False)
    conv(14, "Conv", "L13", "L14", ch(256), 1, 1)
    upsample(15, "Upsample", "L14", "L15")
    concat(16, "Concat", ["L15", "L4"], "L16")
    c3(17, "L16", ch(256), reps(3), False)
    conv(18, "Conv", "L17", "L18", ch(256), 3, 2)
    concat(19, "Concat", ["L18", "L14"], "L19")
    c3(20, "L19", ch(512), reps(3), False)
    conv(21, "Conv", "L20", "L21", ch(512), 3, 2)
    concat(22, "Concat", ["L21", "L10"], "L22")
    c3(23, "L22", ch(1024), reps(3), False)
    no = 3 * (nc + 5)
    conv(24, "Detect.m0", "L17", "D0", no, 1, 1, act=False)
    conv(24, "Detect.m1", "L20", "D1", no, 1, 1, act=False)
    conv(24, "Detect.m2", "L23", "D2", no, 1, 1, act=False)
    return dict(ops=ops, shape=shape, imgsz=imgsz, nc=nc, outputs=["D0", "D1", "D2"])
