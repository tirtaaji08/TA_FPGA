
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dump semua konvolusi dari model YOLOv5n buatanmu ke CSV, untuk dicocokkan dengan yolov5n_step1.py.
 
File .pt YOLOv5 menyimpan objek model yang merujuk ke modul 'models' dan 'utils' milik repo YOLOv5,
jadi folder repo itu harus bisa ditemukan Python. Tiga cara (pilih satu):
 
  A) Beri lokasi repo lewat --repo (paling mudah, bisa dijalankan dari folder mana pun):
       python3 dump_convs_torch.py /path/ke/model.pt --repo /path/ke/yolov5 --imgsz 320 --out my_model_convs.csv
 
  B) Jalankan dari dalam folder repo YOLOv5 (yang berisi folder models/ dan utils/):
       cd /path/ke/yolov5
       python3 /path/ke/dump_convs_torch.py /path/ke/model.pt --imgsz 320 --out /path/ke/my_model_convs.csv
 
  C) Atur PYTHONPATH:
       PYTHONPATH=/path/ke/yolov5 python3 dump_convs_torch.py /path/ke/model.pt --imgsz 320
 
Lalu cocokkan:
  python3 yolov5n_step1.py --imgsz 320 --nc 2 --compare my_model_convs.csv
"""
import argparse
import csv
import os
import sys
 
 
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", help="file .pt hasil latihan/fine-tune")
    ap.add_argument("--repo", default=None, help="folder repo YOLOv5 (yang berisi models/ dan utils/)")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--out", default="my_model_convs.csv")
    a = ap.parse_args()
 
    # Tambahkan repo YOLOv5 ke jalur pencarian modul SEBELUM memuat checkpoint.
    if a.repo:
        if not os.path.isdir(os.path.join(a.repo, "models")):
            sys.exit(f"[galat] '{a.repo}' tidak berisi folder models/ - bukan repo YOLOv5?")
        sys.path.insert(0, os.path.abspath(a.repo))
    else:
        sys.path.insert(0, os.getcwd())
    try:
        import models.yolo  # noqa: F401  (hanya memastikan repo terbaca)
    except ModuleNotFoundError:
        sys.exit("[galat] Modul 'models' tidak ditemukan. Pakai --repo /path/ke/yolov5 "
                 "atau jalankan dari dalam folder repo YOLOv5.")
 
    import torch
 
    try:
        ckpt = torch.load(a.weights, map_location="cpu", weights_only=False)
    except TypeError:                       # PyTorch lama tanpa argumen weights_only
        ckpt = torch.load(a.weights, map_location="cpu")
 
    if isinstance(ckpt, dict) and ("ema" in ckpt or "model" in ckpt):
        model = (ckpt.get("ema") or ckpt["model"])
    else:
        sys.exit("[galat] Isi file bukan checkpoint YOLOv5 penuh (kunci 'model'/'ema' tidak ada). "
                 "Jika ini hanya state_dict, bangun modelnya dulu dari yaml lalu muat bobotnya.")
    model = model.float().eval()
 
    rows = []
 
    def hook(m, inp, outp):
        x = inp[0]
        rows.append(dict(cin=m.in_channels, cout=m.out_channels, k=m.kernel_size[0], stride=m.stride[0],
                         hin=x.shape[2], win=x.shape[3], hout=outp.shape[2], wout=outp.shape[3]))
 
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            m.register_forward_hook(hook)
    with torch.no_grad():
        model(torch.zeros(1, 3, a.imgsz, a.imgsz))
 
    with open(a.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} konvolusi ditulis ke {a.out}")
    nc = getattr(model, "nc", None)
    if nc is not None:
        print(f"jumlah kelas model (nc) = {nc}")
 
 
if __name__ == "__main__":
    main()
 
