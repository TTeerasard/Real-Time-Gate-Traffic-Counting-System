# Real-Time Gate Traffic Counting System

ระบบตรวจจับและนับจำนวนยานพาหนะ (`Car` และ `Motorcycle`) แบบเรียลไทม์ในโซนเฉพาะของประตูทางเข้า-ออก (Gate 1 – Gate 4) โดยนำโมเดลที่ Fine-Tune แล้ว (`final.pt` อ้างอิงสถาปัตยกรรม **YOLO11s**) มาใช้งานร่วมกับ `Ultralytics ObjectCounter` รวมถึงโมดูล `SORT` tracker

## Project Structure

```text
Real-Time-Gate-Traffic-Counting-System/
├── .gitignore
├── README.md
├── requirements.txt
├── configs/
│   ├── dataset.yaml
│   └── zones.yaml
├── src/
│   ├── count_object.py
│   ├── inspect_weights.py
│   └── sort.py
├── assets/
│   ├── confusion_matrix.png
│   ├── confusion_matrix_normalized.png
│   ├── gate1_pretrained.png
│   ├── gate1_finetuned.png
│   ├── gate4_pretrained.png
│   └── gate4_finetuned.png

└── weights/

└── weights/
 
