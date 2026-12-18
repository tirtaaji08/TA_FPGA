# -*- coding: utf-8 -*-
"""
Primitif golden model (numpy). Aturan angka di sini = aturan angka yang harus ditiru RTL.

 - Konvolusi INT8 x INT8 dihitung dengan matmul float64 (eksak sampai 2^53) lalu dibulatkan ke int64.
 - Requantisasi: y = clip( (acc * M0 + 2^(n-1)) >> n ), M0 bilangan bulat 'mbits' bit, n geser kanan,
   dibulatkan 'half-up' (tambah setengah lalu geser aritmetika). Per channel keluaran.
 - SiLU: LUT 2^pre_bits entri atau PWL (aproksimasi linear sepotong-sepotong).
"""
import math
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# ----------------------------------------------------------------------------- konvolusi
def conv2d(x, w, b, s, p):
    """x [C,H,W], w [Co,Ci,k,k] (float64) -> [Co,Ho,Wo]."""
    Co, Ci, k, _ = w.shape
    C, H, W = x.shape
    assert C == Ci, f"channel masukan {C} != {Ci}"
    if k == 1 and s == 1 and p == 0:
        out = x.reshape(C, -1).T @ w.reshape(Co, Ci).T
        Ho, Wo = H, W
    else:
        xp = np.pad(x, ((0, 0), (p, p), (p, p)))
        win = sliding_window_view(xp, (k, k), axis=(1, 2))[:, ::s, ::s]     # [C,Ho,Wo,k,k]
        Ho, Wo = win.shape[1], win.shape[2]
        cols = win.transpose(1, 2, 0, 3, 4).reshape(Ho * Wo, C * k * k)
        out = cols @ w.reshape(Co, -1).T
    out = out.T.reshape(Co, Ho, Wo)
    if b is not None:
        out = out + b[:, None, None]
    return out


def silu(x):
    return x / (1.0 + np.exp(-x))


# ----------------------------------------------------------------------------- kuantisasi
def quantize_weights(w):
    """Simetris, per channel keluaran: skala = max|w|/127, nilai di [-127,127]."""
    amax = np.abs(w).reshape(w.shape[0], -1).max(axis=1)
    sw = np.where(amax > 0, amax / 127.0, 1.0)
    qw = np.clip(np.rint(w / sw[:, None, None, None]), -127, 127)
    return qw.astype(np.int64), sw


def fixed_mult(M, mbits=16):
    """M ~= M0 * 2^-n dengan M0 < 2^mbits, n >= 1. Mengembalikan (M0, n) bertipe int64."""
    M = np.atleast_1d(np.asarray(M, dtype=np.float64))
    f, e = np.frexp(M)
    M0 = np.rint(f * (1 << mbits)).astype(np.int64)
    n = (mbits - e).astype(np.int64)
    full = M0 == (1 << mbits)
    M0 = np.where(full, M0 >> 1, M0)
    n = np.where(full, n - 1, n)
    low = n < 1                                  # M sangat besar (tidak terjadi pada YOLOv5n normal)
    M0 = np.where(low, M0 << (1 - n), M0)
    n = np.where(low, 1, n)
    M0 = np.where(M > 0, M0, 0)
    return M0, n


def requant(acc, M0, n, lo=-128, hi=127):
    """acc int64 [C,H,W]; M0, n per channel. Pembulatan half-up (tambah 2^(n-1) lalu geser aritmetika)."""
    M0 = np.asarray(M0, dtype=np.int64)
    n = np.asarray(n, dtype=np.int64)
    if M0.ndim:
        M0 = M0[:, None, None]
        n = n[:, None, None]
    half = np.left_shift(np.int64(1), n - 1)
    y = np.right_shift(acc * M0 + half, n)
    return np.clip(y, lo, hi)


# ----------------------------------------------------------------------------- aktivasi SiLU
def pwl_optimize(nseg, lo=-8.0, hi=8.0, grid=2001, snap=1.0 / 16):
    """Cari titik pemisah (nseg segmen antara lo dan hi) yang meminimalkan galat maksimum interpolasi
    linier terhadap SiLU: tiap segmen diperpanjang selama galat tali-busurnya <= eps; eps dicari
    dengan bisection. Titik pemisah dibulatkan ke kelipatan 'snap' (ramah hardware)."""
    xs = np.linspace(lo, hi, grid)
    fs = silu(xs)

    def chord_err(i, j):
        t = (xs[i:j + 1] - xs[i]) / (xs[j] - xs[i])
        dev = fs[i:j + 1] - (fs[i] + t * (fs[j] - fs[i]))
        return 0.5 * (dev.max() - dev.min())        # garis digeser ke tengah deviasi (minimax, tanpa bias)

    def build(eps):
        idx = [0]
        while idx[-1] < grid - 1:
            a = idx[-1]
            l, h = a + 1, grid - 1
            if chord_err(a, h) <= eps:
                idx.append(h)
                continue
            while l < h:                                    # bisection (galat naik terhadap panjang)
                m = (l + h + 1) // 2
                if chord_err(a, m) <= eps:
                    l = m
                else:
                    h = m - 1
            idx.append(l)
            if len(idx) > nseg + 1:
                return None
        return idx if len(idx) - 1 <= nseg else None

    eps_lo, eps_hi = 1e-6, 1.0
    for _ in range(40):
        mid = 0.5 * (eps_lo + eps_hi)
        if build(mid) is None:
            eps_lo = mid
        else:
            eps_hi = mid
    b = xs[build(eps_hi)]
    if snap:
        b = np.unique(np.round(b / snap) * snap)
        b[0], b[-1] = lo, hi
    return [float(v) for v in b]


_PWL_CACHE = {}


def pwl_preset(nseg):
    if nseg not in _PWL_CACHE:
        _PWL_CACHE[nseg] = pwl_optimize(nseg)
    return _PWL_CACHE[nseg]


def pwl_params(breaks, fine=4001):
    """Per segmen: kemiringan m dan intersep c (y = m*x + c). Garis = tali busur digeser ke tengah deviasi
    sehingga galat maksimum segmen minimum dan tidak bias. Segmen tidak harus kontinu (hardware: tabel m, c)."""
    b = np.asarray(breaks, dtype=np.float64)
    m = np.zeros(len(b) - 1)
    c = np.zeros(len(b) - 1)
    for i in range(len(b) - 1):
        x = np.linspace(b[i], b[i + 1], fine)
        f = silu(x)
        m[i] = (f[-1] - f[0]) / (x[-1] - x[0])
        base = f[0] - m[i] * x[0]
        dev = f - (m[i] * x + base)
        c[i] = base + 0.5 * (dev.max() + dev.min())
    return b, m, c


def pwl_eval(x, breaks):
    """SiLU aproksimasi: tabel (m, c) per segmen; ekor kiri = 0, ekor kanan = x (identitas)."""
    b, m, c = pwl_params(breaks)
    idx = np.clip(np.searchsorted(b, x, side="right") - 1, 0, len(m) - 1)
    y = m[idx] * x + c[idx]
    y = np.where(x < b[0], 0.0, y)
    return np.where(x > b[-1], x, y)


def build_lut(s_pre, s_out, pre_bits=8):
    q = np.arange(-(1 << (pre_bits - 1)), 1 << (pre_bits - 1))
    y = silu(q * s_pre)
    return np.clip(np.rint(y / s_out), -128, 127).astype(np.int64)


# ----------------------------------------------------------------------------- operasi non-konvolusi
def add_q(a, sa, b, sb, so, mbits=16):
    Ma, Mb = sa / so, sb / so
    f, e = math.frexp(max(Ma, Mb))
    n = mbits - e
    M0a, M0b = int(round(Ma * (1 << n))), int(round(Mb * (1 << n)))
    y = (a.astype(np.int64) * M0a + b.astype(np.int64) * M0b + (1 << (n - 1))) >> n
    return np.clip(y, -128, 127)


def rescale_q(x, sx, so, mbits=16):
    M0, n = fixed_mult(sx / so, mbits)
    return requant(x.astype(np.int64), M0[0], n[0])


def maxpool5(x, padval):
    xp = np.pad(x, ((0, 0), (2, 2), (2, 2)), constant_values=padval)
    return sliding_window_view(xp, (5, 5), axis=(1, 2)).max(axis=(3, 4))


def upsample2(x):
    return np.repeat(np.repeat(x, 2, axis=1), 2, axis=2)
