# Digit Finder

ระบบตรวจจับเลขลายมือ 0–9 ด้วย YOLO11n และ FastAPI ส่งภาพหนึ่งภาพเพื่อหาตัวเลขได้หลายตำแหน่ง

## เปิดใช้งานบน Windows

1. ดับเบิลคลิก `start.cmd` เพื่อเปิดเซิร์ฟเวอร์ หากเปิดเซิร์ฟเวอร์ไว้แล้ว ให้เข้าหน้าเว็บได้ทันที
2. เปิด [หน้าเว็บ Digit Finder](http://127.0.0.1:8000/) เลือกภาพตัวอย่างหรืออัปโหลด JPEG, PNG หรือ WebP ขนาดไม่เกิน 10 MB
3. ปรับค่าความมั่นใจขั้นต่ำแล้วกด **ตรวจจับตัวเลข** เพื่อวิเคราะห์ภาพเดิมอีกครั้ง

โมเดลที่เทรนแล้วอยู่ใน `models/best.pt` เซิร์ฟเวอร์ใช้ไฟล์ `models/best.onnx` และตรวจจับด้วย CPU หากเปิดจาก `start.cmd` ให้กด `Ctrl+C` ในหน้าต่างนั้นเพื่อหยุดเซิร์ฟเวอร์

หากย้ายเครื่อง ให้ติดตั้ง Python 3.10 ขึ้นไปและรันคำสั่งนี้ในโฟลเดอร์โปรเจกต์

```powershell
python -m pip install -r requirements.txt
```

## เรียก API

[Swagger UI](http://127.0.0.1:8000/docs) ใช้ลองส่งไฟล์จากเบราว์เซอร์ได้

```powershell
curl.exe -F "file=@web/samples/1.jpg" "http://127.0.0.1:8000/predict?conf=0.35"
```

API ตอบกลับเป็นอาร์เรย์ แต่ละรายการมี `class` เป็นตัวเลขในรูปข้อความ `confidence` อยู่ระหว่าง 0 ถึง 1 และ `box` เป็น `[x1, y1, x2, y2]` ในหน่วยพิกเซลของภาพหลังปรับทิศทางตาม EXIF หากไม่พบตัวเลข API จะตอบ `[]`

## Deploy จาก GitHub ไป Vercel

1. ให้เจ้าของรีโปเปิด [Vercel New Project](https://vercel.com/new) แล้วนำเข้า `sirawithh67-maker/Digit-Finder`
2. ใช้ Framework Preset **FastAPI** และ Root Directory `.` แล้วกด **Deploy**
3. เปิด URL ที่ Vercel สร้างและลองภาพตัวอย่าง หน้าเว็บและ `/predict` ใช้โดเมนเดียวกัน หลังเชื่อม GitHub แล้ว การ push ไป `main` จะ deploy เวอร์ชันใหม่โดยอัตโนมัติ

บน Vercel หน้าเว็บและ API รองรับไฟล์ภาพสูงสุด 4 MB เพื่อเผื่อขนาดส่วนหัวของ multipart ภายในเพดานของ Vercel Functions [Vercel Functions limits](https://vercel.com/docs/functions/limitations#request-body-size)

## เทรนซ้ำและดูผล

```powershell
python -m pip install -r requirements-train.txt
python train.py
```

สคริปต์จะประกอบภาพจากตัวอย่างเลขลายมือใน [scikit-learn `load_digits`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) และสร้างกรอบ YOLO อัตโนมัติ โดยแยกตัวอย่างเลขต้นฉบับก่อนประกอบเป็นภาพเทรน 640 ภาพ ภาพตรวจสอบ 120 ภาพ และภาพทดสอบ 120 ภาพ สคริปต์ใช้ GPU เมื่อ PyTorch เห็น CUDA และดาวน์โหลด `yolo11n.pt` หากไม่มีไฟล์ใน `models/` เมื่อเทรนและประเมินเสร็จแล้วจะอัปเดต `models/best.pt`, `models/best.onnx` และ `models/metrics.json` ให้เปิดเซิร์ฟเวอร์ใหม่เพื่อโหลดโมเดลล่าสุด

การเทรน 24 รอบได้ mAP@0.50 ที่ 99.42% และ mAP@0.50–0.95 ที่ 98.90% บนชุดทดสอบที่ประกอบด้วยวิธีเดียวกับชุดเทรน ผลบนภาพถ่ายจริงอาจต่างจากชุดนี้ โดยเฉพาะภาพที่มีลายเส้น พื้นหลัง หรือมุมกล้องต่างจากภาพตัวอย่าง
