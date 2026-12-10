# Real-Time Gate Traffic Counting System

ระบบตรวจจับและนับจำนวนยานพาหนะ (`Car` และ `Motorcycle`) แบบเรียลไทม์ในโซนเฉพาะของประตูทางเข้า-ออก (Gate 1 – Gate 4) โดยนำโมเดลที่ Fine-Tune แล้ว (`yolo11s_gate_traffic_v1.pt` / `final.pt` อ้างอิงสถาปัตยกรรม **YOLO11s**) มาใช้งานร่วมกับ `Ultralytics ObjectCounter`

## Project Structure

```text
Real-Time-Gate-Traffic-Counting-System/
├── .gitignore
├── README.md
├── requirements.txt
├── configs/
│   ├── dataset.yaml        # คลาสสำหรับเทรน/ประเมินผล (0: Car, 1: Motorcycle)
│   └── zones.yaml          # พิกัด polygon ของโซนนับรถแต่ละพื้นที่
├── src/
│   ├── count_object.py     # สคริปต์หลักสำหรับตรวจจับและนับยานพาหนะตามโซน
│   ├── inspect_weights.py  # สคริปต์ตรวจสอบ metadata ภายในไฟล์ .pt
│   └── sort.py             # โมดูล SORT tracker เสริมสำหรับงาน custom tracking
├── assets/
│   ├── confusion_matrix.png
│   ├── confusion_matrix_normalized.png
│   ├── gate1_pretrained.png
│   ├── gate1_finetuned.png
│   ├── gate4_pretrained.png
│   └── gate4_finetuned.png
└── weights/
    └── .gitkeep            # โฟลเดอร์สำหรับวางไฟล์ weights (.pt) จาก Releases
```

## Validation Results (`conf=0.35`)

เปรียบเทียบผลประเมินระหว่างโมเดล Pretrained (`yolo11m`) กับโมเดลที่ Fine-Tune แล้ว (`final.pt` / YOLO11s) บนชุดข้อมูล Validation ของแต่ละพื้นที่:

| Area | Model | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Gate 1 (303 imgs) | Pretrained (`yolo11m`) | 0.159 | 0.319 | 0.215 | 0.108 |
| Gate 1 (303 imgs) | Fine-Tuned (`final.pt`) | 0.818 | 0.784 | 0.846 | 0.578 |
| Gate 4 (300 imgs) | Pretrained (`yolo11m`) | 0.029 | 0.058 | 0.017 | 0.009 |
| Gate 4 (300 imgs) | Fine-Tuned (`final.pt`) | 0.872 | 0.816 | 0.870 | 0.538 |

### Visual Comparisons

| Normalized Confusion Matrix | Gate 1 Fine-Tuned | Gate 4 Fine-Tuned |
| :---: | :---: | :---: |
| ![Confusion Matrix Normalized](assets/confusion_matrix_normalized.png) | ![Gate 1 Fine-Tuned](assets/gate1_finetuned.png) | ![Gate 4 Fine-Tuned](assets/gate4_finetuned.png) |

<details>
<summary>ดูภาพเปรียบเทียบก่อน Fine-Tune (Pretrained) และ Confusion Matrix แบบดิบ</summary>

* **Gate 1 Pretrained:** `assets/gate1_pretrained.png`
* **Gate 4 Pretrained:** `assets/gate4_pretrained.png`
* **Confusion Matrix (Raw):** `assets/confusion_matrix.png`

</details>

## Installation & Quick Start

1. **ติดตั้ง Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **ดาวน์โหลด Model Weights**
   ดาวน์โหลดไฟล์ `yolo11s_gate_traffic_v1.pt` จากหน้า [GitHub Releases](../../releases) แล้วนำไปวางไว้ที่ `weights/yolo11s_gate_traffic_v1.pt`

3. **กำหนดพิกัดโซน (`configs/zones.yaml`)**
   ปรับค่าพิกัด `[x, y]` ให้ตรงกับมุมกล้องและความละเอียดวิดีโอของหน้างาน:
   ```yaml
   default_region:
     - [200, 240]
     - [500, 240]
     - [1400, 500]
     - [260, 700]
   ```

4. **รันตรวจจับและนับยานพาหนะ**
   * รันกับไฟล์วิดีโอและแสดงหน้าต่างผลลัพธ์:
     ```bash
     python src/count_object.py --source path/to/video.mp4 --weights weights/yolo11s_gate_traffic_v1.pt --zone-name default_region --show
     ```
   * รันกับกล้องเว็บแคม (`--source 0`) โดยไม่บันทึกไฟล์วิดีโอ:
     ```bash
     python src/count_object.py --source 0 --no-save --show
     ```
   * ตรวจสอบข้อมูลภายในไฟล์ `.pt`:
     ```bash
     python src/inspect_weights.py --weights weights/yolo11s_gate_traffic_v1.pt
     ```