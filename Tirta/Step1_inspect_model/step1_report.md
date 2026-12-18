# Langkah 1 - laporan beban YOLOv5n dan estimasi FDCA

Konfigurasi model: input 320x320, nc = 2 -> channel Detect = 21

## 0. Uji kewarasan struktur (YOLOv5n 640x640, nc=80)
- Jumlah konvolusi: 60
- Total MAC: 2.234 G  (= 4.47 GFLOPs)
- Parameter (BN dilebur): 1,867,405
- Parameter (BN belum dilebur): 1,872,157
- Pembanding dari ingatanku atas keluaran Ultralytics: sekitar 4.5 GFLOPs, 1,867,405 parameter (dilebur) dan 1,872,157 (belum dilebur). Kalau angka di atas dekat, struktur di skrip ini sesuai yolov5n.yaml. Cocokkan tetap dengan modelmu lewat --compare.

## 1. Beban hitung model-mu (320x320, nc=2)
- Konvolusi: 60 buah; total 516.6 juta MAC (1.03 GFLOPs)
- Parameter (INT8 + bias INT32): 1735 KB weight+bias
- Operasi pendamping: ADD 7, CONCAT 13 (tanpa komputasi), UPSAMPLE 2, MAXPOOL 3
- Total operasi urut (tanpa CONCAT): 72

| Mode | Jumlah | MAC (juta) | Porsi MAC |
|---|---|---|---|
| 6x6 s2 | 1 | 44.2 | 8.6% |
| 3x3 s2 | 6 | 147.5 | 28.5% |
| 3x3 s1 | 11 | 162.2 | 31.4% |
| 1x1 | 39 | 158.9 | 30.8% |
| 1x1 (Detect) | 3 | 3.8 | 0.7% |

Total semua 1x1 (termasuk Detect): 31.5% dari beban hitung.

## 2. Estimasi FDCA (Lee et al.) di KV260

Asumsi (ubah lewat argumen CLI):
- 1 FDCA = 4 channel masukan x 8 channel keluaran = 32 KU = 288 PE; n FDCA = n x 288 PE
- Tiap KU menghasilkan 1 piksel keluaran/clock; overhead 32 clock per putaran
- Bandwidth DDR efektif untuk akselerator: 3.0 GB/s (ASUMSI: ukur di board; kamera/monitor memakai DDR yang sama)
- ADD/UPSAMPLE/MAXPOOL: 16 elemen/clock; CONCAT tidak makan waktu
- Batas atas (opt): input dibaca sekali, memori dan komputasi tumpang-tindih sempurna
- Batas bawah (pes): input dibaca ulang tiap putaran filter keluaran, tanpa tumpang-tindih
- Belum termasuk waktu PS: pra-pemrosesan, decode/NMS, gambar kotak, tampilan
- Kesesuaian resource KV260 (sekitar 1.248 DSP): dugaan 1-2 DSP per PE (paper Lee: 2.304 DSP untuk 1.152 PE)

| FDCA | PE | DSP (1/PE - 2/PE) | f (MHz) | FPS hanya-komputasi | FPS opt | FPS pes | utilisasi konv |
|---|---|---|---|---|---|---|---|
| 1 | 288 | 288 - 576 | 200 | 28 | 28 | 21 | 25% |
| 1 | 288 | 288 - 576 | 250 | 35 | 35 | 24 | 25% |
| 1 | 288 | 288 - 576 | 300 | 42 | 41 | 28 | 25% |
| 2 | 576 | 576 - 1152 | 200 | 55 | 55 | 33 | 25% |
| 2 | 576 | 576 - 1152 | 250 | 69 | 68 | 37 | 25% |
| 2 | 576 | 576 - 1152 | 300 | 83 | 81 | 41 | 25% |
| 4 | 1152 | 1152 - 2304 | 200 | 110 | 106 | 46 | 25% |
| 4 | 1152 | 1152 - 2304 | 250 | 137 | 129 | 51 | 25% |
| 4 | 1152 | 1152 - 2304 | 300 | 165 | 149 | 54 | 25% |

### Ringkasan per mode (2 FDCA, 200 MHz)

| Mode | Porsi MAC | Porsi waktu komputasi | Utilisasi PE |
|---|---|---|---|
| 6x6 s2 | 8.6% | 2.9% | 75% |
| 3x3 s2 | 28.5% | 8.0% | 89% |
| 3x3 s1 | 31.4% | 8.6% | 91% |
| 1x1 | 30.8% | 78.4% | 10% |
| 1x1 (Detect) | 0.7% | 2.0% | 9% |

### Layer paling lama (2 FDCA, 200 MHz, model optimis)

| Layer | Operasi | Mode | Cin->Cout | Keluaran | Clock | Utilisasi | Terikat |
|---|---|---|---|---|---|---|---|
| L9 | SPPF.cv2 | 1x1 | 512->256 | 10x10 | 270,336 | 8% | komputasi |
| L8 | C3.cv3 | 1x1 | 256->256 | 10x10 | 135,168 | 8% | komputasi |
| L23 | C3.cv3 | 1x1 | 256->256 | 10x10 | 135,168 | 8% | komputasi |
| L6 | C3.cv3 | 1x1 | 128->128 | 20x20 | 110,592 | 10% | komputasi |
| L13 | C3.cv1 | 1x1 | 256->64 | 20x20 | 110,592 | 10% | komputasi |
| L13 | C3.cv2 | 1x1 | 256->64 | 20x20 | 110,592 | 10% | komputasi |
| L13 | C3.cv3 | 1x1 | 128->128 | 20x20 | 110,592 | 10% | komputasi |
| L20 | C3.cv3 | 1x1 | 128->128 | 20x20 | 110,592 | 10% | komputasi |

Konvolusi yang terikat memori (model optimis): 0 dari 60.

### Sensitivitas (model optimis, FPS hanya-komputasi / FPS opt)

Konfigurasi: 2 FDCA, 200 MHz.

| Skenario | FPS hanya-komputasi | FPS opt |
|---|---|---|
| overhead 0 clock/putaran | 62 | 61 |
| overhead 32 clock/putaran | 55 | 55 |
| overhead 128 clock/putaran | 42 | 41 |
| mode 1x1 apa adanya di paper (1/9 PE) | 55 | 55 |
| 1x1 hipotetis 3x lebih cepat (3 baris PE) | 118 | 114 |
| 1x1 hipotetis 9x lebih cepat (semua PE, batas atas) | 190 | 166 |

## 3. Kebutuhan memori

- Weight + bias seluruh model: 1735 KB (dibaca sekali per frame)
- Weight layer terbesar: L7 Conv 289.0 KB; L8 C3.m0.cv2 144.5 KB; L21 Conv 144.5 KB
- Peta fitur terbesar (INT8): L0 Conv masuk 300.0 KB / keluar 400.0 KB; L1 Conv masuk 400.0 KB / keluar 200.0 KB; L2 C3.cv1 masuk 200.0 KB / keluar 100.0 KB
- Puncak memori aktif tingkat-layer: 700.0 KB (di layer 0; belum menghitung temporer di dalam blok C3)

Tensor yang harus ditahan lama (dipakai lagi minimal 2 layer kemudian):

| Dari layer | Dipakai terakhir di | Ukuran | Catatan |
|---|---|---|---|
| L4 | L16 | 100.0 KB | skip ke neck |
| L6 | L12 | 50.0 KB | skip ke neck |
| L10 | L22 | 12.5 KB | skip ke neck |
| L14 | L19 | 25.0 KB | skip ke neck |
| L17 | Detect | 100.0 KB | juga dipakai Detect |
| L20 | Detect | 50.0 KB | juga dipakai Detect |

Jumlah tensor tahan-lama: 337.5 KB. Konv Detect boleh dijalankan segera setelah tensor masukannya jadi (urutan descriptor bebas selama DAG terpenuhi).

## 4. Perbandingan dengan model buatanmu
- Konvolusi di model-mu: 60; di skrip ini: 60
- HASIL: struktur konvolusi SAMA PERSIS (cin, cout, k, stride, ukuran keluaran).

