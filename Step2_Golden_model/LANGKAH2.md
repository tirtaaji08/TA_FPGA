# Langkah 2 - golden model INT8 (urutan kerja)

Semua perintah dijalankan di folder yang berisi skrip-skrip ini, di virtualenv yang ada PyTorch
(kecuali selftest/compare/eval yang hanya butuh numpy, opencv-python, pyyaml tidak perlu).
Ganti path sesuai komputermu. `YOLOV5=/home/tirtaajin/TA_FPGA/yolov5`, `BEST=<checkpoint fine-tune 2 kelas>`.

## 2.0 Siapkan
- Checkpoint hasil fine-tune (nc=2), BUKAN model COCO asli.
- Dataset format YOLO: `images/train`, `images/val`, `labels/train`, `labels/val` (+ `data.yaml`).
- `pip install numpy opencv-python` (jika belum).

## 2.1 Baseline float (pakai val.py bawaan YOLOv5)
    cd $YOLOV5
    python3 val.py --weights $BEST --data /path/data.yaml --img 320 --batch 16 --task val
Catat mAP@0.5 dan mAP@0.5:0.95 (ini patokan "sumber kebenaran" dari YOLOv5).

## 2.2 Ekspor bobot float yang BN-nya sudah dilebur, lalu buktikan golden float = PyTorch
    python3 s2_01_export_fused.py $BEST --repo $YOLOV5 --imgsz 320 --out fused_params.npz
    python3 s2_01b_verify_float.py --npz fused_params.npz
Syarat lanjut: semua keluaran Detect "LULUS" (galat relatif < 1e-4). Jika tidak, STOP dan kirim keluarannya.

## 2.3 Uji mandiri komponen golden (tanpa data)
    python3 selftest.py

## 2.4 Kalibrasi dan bandingkan float vs INT8 (galat numerik, tanpa label)
    python3 s2_02_compare.py --npz fused_params.npz --images /path/images/train --nc 2 --imgsz 320 --n-calib 100 --n-eval 20
Lihat tabel konfigurasi dan `tensor_sqnr.csv` (layer paling merusak).

## 2.5 Ukur mAP float vs INT8 (golden) - keputusan kuantisasi diambil dari sini
    python3 s2_03_eval_map.py --npz fused_params.npz --val /path/images/val --calib /path/images/train --nc 2 --imgsz 320 --n-calib 100 --max-images 300
Tambah konfigurasi dengan --cfg "act=lut,pre_bits=8,concat=rescale" dst.

## 2.6 Keputusan (isi tabel ini dari hasil 2.5)
act (lut/pwl/float), pre_bits, concat (unify/rescale), detect_out (int8/acc), persentil kalibrasi (--pct).

putaran 1

| konfigurasi | mAP@0.5 | mAP@0.5:0.95 | selisih mAP@0.5 vs float |
|---|---|---|---|
| `float` | 99.50% | 90.88% |  |
| `act=float,concat=rescale,detect_out=acc` | 99.50% | 89.37% | +0.00 poin |
| `act=float,concat=unify,detect_out=int8` | 99.50% | 79.50% | +0.00 poin |
| `act=lut,pre_bits=8,concat=unify,detect_out=int8` | 99.42% | 79.75% | -0.08 poin |
| `act=lut,pre_bits=8,concat=rescale,detect_out=int8` | 99.50% | 80.55% | +0.00 poin |
| `act=lut,pre_bits=8,concat=unify,detect_out=acc` | 99.50% | 89.03% | +0.00 poin |

## 2.7 Ekspor final + test vector untuk RTL
    python3 s2_04_export_int8.py --npz fused_params.npz --calib /path/images/train --nc 2 --imgsz 320 \
        --cfg "<konfigurasi pilihanmu>" --out-dir int8_export --vec-image /path/satu.jpg
