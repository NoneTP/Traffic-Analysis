# Traffic Analysis | บันทึกการทดลอง ML

## Day 1 — เลือกข้อมูลสำหรับกล้องใหม่

**เริ่มตรวจภาพจาก Thai Vehicle Classification Dataset (TR1) ก่อน** เพราะมีกรอบรถกระบะจากกล้องไทย แยกคลิปจากกล้องไทยชุดใหม่ไว้ทดสอบการนับ และใช้ MIO-TCD เป็นตัวเลือกเสริมถ้าเงื่อนไขการใช้และความหมายของป้ายตรงกัน ยังไม่ได้เลือกชุดฝึกขั้นสุดท้ายหรือฝึกโมเดล

เป้าหมายหนึ่งเดือนคือเดโมจากไฟล์วิดีโอกล้องคงที่บนถนนไทยช่วงกลางวัน ตั้งแต่ตรวจจับ ติดตาม นับรถข้ามเส้น จนถึงแสดงผลบน Dashboard ใช้เครื่อง local เตรียมข้อมูลและเริ่มจาก Cloud ฟรีสำหรับฝึก เลือกโมเดลโดยดูทั้งความแม่นยำและความเร็ว

Puntawit ตั้งเป้า Car, Truck, Motorcycle, Pickup, Van และ Bus ทบทวนทั้งหกคลาสปลายสัปดาห์แรก [แผนทีม J1](superpowers/plans/2026-10-28-traffic-analysis.md#j1-agree-what-crosses-the-boundary) ยังระบุสี่คลาส จึงต้องตกลงกับ NoneTP เรื่องชื่อ ขอบเขต และผลรวมใน API ก่อนส่งข้อมูลจริง

## อ่านป้ายกำกับอย่างไร

Classification บอกว่าภาพรถคันเดียวเป็นรถอะไร ส่วน Detection ระบุทั้งประเภทและกรอบของรถแต่ละคันในภาพเต็ม Tracking ต้องเชื่อมรถคันเดิมข้ามเฟรม จึงต้องมีวิดีโอต่อเนื่องสำหรับวัดการนับรถ แม้ชุดฝึกตัวตรวจจับจะเป็นภาพนิ่งได้

ตัวอย่างสมมติบนภาพ 1,000 × 500 พิกเซล กรอบมุมซ้ายบน (400, 200) ขวาล่าง (600, 300) กว้าง 200 สูง 100 พิกเซล

| รูปแบบ | เก็บกรอบเดียวกันอย่างไร |
|---|---|
| [YOLO](https://docs.ultralytics.com/datasets/detect/) | TXT หนึ่งบรรทัดต่อกรอบ เช่น `4 0.5 0.5 0.2 0.2` ใน TR1 หมายถึง pickup ตามด้วยจุดกึ่งกลาง ความกว้างและความสูงเทียบกับขนาดภาพ |
| [COCO](https://docs.aws.amazon.com/rekognition/latest/customlabels-dg/md-coco-overview.html) | JSON เชื่อม image_id กับ category_id และ bbox แบบ [400, 200, 200, 100] คือมุมซ้ายบนและขนาดในหน่วยพิกเซล |
| [Pascal VOC](https://docs.cvat.ai/docs/dataset_management/formats/format-voc/) | XML ต่อภาพ ระบุชื่อคลาสและมุม xmin, ymin, xmax, ymax ตรวจจุดเริ่มนับพิกเซลก่อนแปลง |

เลข 4 เป็นรหัสในไฟล์ต้นทางเท่านั้น ต้องแปลงผ่านชื่อคลาสก่อนรวมชุดข้อมูล การตรวจกรอบด้วยตาคือวาดกรอบทับภาพต้นฉบับแล้วตรวจทั้งตำแหน่ง ชนิดรถ และรถที่ตกหล่น

## เปรียบเทียบแหล่งข้อมูล

| แหล่ง | หลักฐาน | ข้อเสนอและข้อจำกัด |
|---|---|---|
| [TR1 จาก Neupane และคณะ](https://github.com/bipulneupane/Thai-Vehicle-Classification-Dataset) · [บทความปี 2022](https://doi.org/10.3390/s22103813) | ผู้จัดทำระบุ 23 กล้องไทย ต้นทาง 25–27 มิ.ย. 2020 มีภาพต่างช่วงเวลาและเพิ่มตัวอย่าง Bus จากงานอื่น | ตัวเลือกหลักสำหรับตรวจจับ ต้องคัดกลางวัน ตรวจ bike และรถตู้ที่อาจถูกจัดเป็น car ผู้จัดทำขอให้อ้างบทความ ตรวจเงื่อนไขแหล่ง Bus และการใช้บน Cloud หรือเผยแพร่ต่อแยกต่างหาก |
| [MIO-TCD Localization](https://tcd.miovision.com/challenge/dataset.html) | 137,743 ภาพจากแคนาดาและสหรัฐฯ มี motorcycle, pickup truck, work van, bus, car และ truck สองประเภท ระบุ CC BY-NC-SA 4.0 | ใช้เสริมเมื่อเงื่อนไขสอดคล้องกับงาน ตรวจ work van เทียบกับรถตู้โดยสารไทยก่อน หลีกเลี่ยงการรวมรถขนาดเล็กที่ติดป้าย motorized vehicle เข้าเป็น Car ตรวจหัวไฟล์ TAR แล้ว ยังไม่ได้ตรวจทุกป้าย |
| [UA-DETRAC งานวิจัยต้นทาง](https://arxiv.org/pdf/1511.04136) | 100 วิดีโอจาก 24 จุด มีกรอบและข้อมูลติดตาม แบ่ง car, bus, van, others | ตัวเลือกสำหรับทดสอบ tracker เมื่อยืนยันการเข้าถึงและสิทธิ์แล้ว ป้าย others แยกอีกสามคลาสของเราไม่ได้ |
| [VTID1 รุ่น 2 จากจังหวัดเลย](https://data.mendeley.com/datasets/r7bthvstxw/2) | 1,410 ภาพขนาด 224 × 224 สำหรับจำแนกประเภท มี 478 ภาพกระบะ รถตู้และจักรยานยนต์รวมใน other vehicles ระบุ CC BY 4.0 | ใช้ศึกษาลักษณะรถ ไม่พบหลักฐานกรอบภาพเต็มสำหรับฝึก detector |

[บัญชีข้อมูลกระทรวงคมนาคม](https://datagov.mot.go.th/en/dataset/otp_66_05) ให้ผลการวิเคราะห์ CSV/XLSX ส่วน [คลิปกรุงเทพฯ 24 วินาที](https://commons.wikimedia.org/wiki/File:Bangkok_Traffic_During_Enduring_Partners_26_(1009429).webm) เป็นภาพประกอบหลายช็อต ยังไม่มีหลักฐานว่ามีกล้องคงที่ต่อเนื่องพอสำหรับวัดการนับ ทั้งสองแหล่งยังไม่ผ่านเกณฑ์วิดีโอทดสอบ

## ตรวจไฟล์จริงของ TR1

ตรวจ [TR1 ZIP](https://drive.google.com/file/d/1v8a8IzCK-l7c89cuT9ChozlEqEsxjymP/view) ขนาด 5,048,486,989 ไบต์ ผ่าน HTTP Range โดยอ่านสารบัญ ZIP64, traffic.yaml และไฟล์ labels/*.txt ทั้ง 9,330 ไฟล์ ตรวจ CRC ของไฟล์ที่อ่าน นับบรรทัดที่ไม่ว่างตาม ID ใน YAML และจับคู่ชื่อไฟล์กับ images/*.jpg โดยตัดนามสกุล ไม่ได้เปิดภาพทุกภาพหรือคำนวณ SHA-256 ของ ZIP ทั้งไฟล์

| ID ต้นทาง | Label | Train | Valid | Test | รวมกรอบ | การใช้ที่เสนอ |
|---|---|---:|---:|---:|---:|---|
| 0 | car | 8,709 | 1,460 | 309 | 10,478 | ตรวจขอบเขต SUV, MPV และ Van |
| 1 | bus | 3,911 | 763 | 254 | 4,928 | ตรวจแหล่งเสริมก่อนใช้ |
| 2 | taxi | 1,257 | 257 | 91 | 1,605 | เลือกตามตัวถัง เช่น แท็กซี่เก๋งเป็น Car |
| 3 | bike | 2,217 | 301 | 54 | 2,572 | ตรวจจักรยานปะปนก่อนใช้เป็น Motorcycle |
| 4 | pickup | 5,061 | 821 | 174 | 6,056 | ตรวจกรณีติดหลังคาหรือดัดแปลง |
| 5 | truck | 1,984 | 530 | 142 | 2,656 | ตรวจเส้นแบ่งกับกระบะ |
| 6 | trailer | 914 | 186 | 79 | 1,179 | ตรวจว่ากรอบคลุมทั้งคันหรือเฉพาะส่วนพ่วงก่อนรวม Truck |

**ผลตรวจโครงสร้าง** พบ 29,474 กรอบ แต่ละแถวมีห้าค่า พิกัดและขนาดอยู่ในช่วง 0–1 และขนาดเป็นบวก จำนวนนี้รวมทุกช่วงเวลาและทุกแหล่ง กรอบรถคันเดิมหลายเฟรมนับหลายครั้ง จึงใช้แทนจำนวนรถจริงไม่ได้ README ระบุ Bus 540 + 4,431 = 4,971 ต่างจากไฟล์จริง 43 กรอบ สาเหตุยังไม่ทราบ

**ภาพที่ต้องเช็ก** มีชื่อ .jpg 9,335 รายการ ใน Train พบสองชื่อขึ้นต้นด้วย ._ ซึ่งอาจเป็นไฟล์เมทาดาทา อีกสามชื่อไม่มี TXT คู่กัน ได้แก่ cam16_f16_frame240, cam20_f6_frame12270 และ cam20_f6_frame12300 ส่วน f10_frame100.txt ว่าง ตรวจภาพก่อนถือว่าไม่มีรถ

**ชุดแบ่งเดิมใช้วัด Cross-Camera ไม่ได้** ชื่อ cam13, cam16, cam18 และ cam19 ปรากฏทั้ง Train และ Test เช่น train/images/cam19_f3_frame4560.jpg กับ test/images/cam19_f3_frame4530.jpg ต่างกันเพียง 30 หมายเลขเฟรม อีกหลายชื่อไม่มี cam จึงต้องตรวจที่มาก่อนระบุว่ากล้องแยกกันจริง

## ข้อเสนอสำหรับวันที่ 2 และปลายสัปดาห์

1. ตรวจภาพจริงเป็นชุดเล็ก เริ่มจาก bike, taxi, pickup และ trailer รวมถึงภาพรถตู้ที่อาจไม่มีกรอบ จดเวลาต่อภาพและแยกกรณีที่ต้องแก้ป้าย หลีกเลี่ยงการปล่อย Van เป็นพื้นหลังในชุดฝึกหกคลาส
2. หาไฟล์วิดีโอกลางวันจากกล้องไทยที่ได้รับอนุญาตให้ใช้ บันทึก URL สิทธิ์ กล้อง จุดติดตั้ง ลำดับคลิป และ hash แยกกล้องก่อนสุ่มเฟรม กันคลิปสำหรับทดสอบการเชื่อมระบบออกจากคลิปสอบสุดท้าย
3. เก็บทุกช่วงจากกล้องเดียวกันไว้ฝั่งเดียว ตรวจวิดีโอซ้ำและที่มาไม่ชัดเจนก่อนนำเข้า ตัดข้อมูลที่พิสูจน์ความเป็นอิสระไม่ได้ออกจากการทดลอง Cross-Camera ใช้ Validation เลือกโมเดลและค่าตั้ง แล้วล็อกก่อนเปิด Test
4. ปลายสัปดาห์สรุปจำนวนกรอบ กล้อง คลิป และรถที่ข้ามเส้นจริงต่อคลาสในแต่ละชุด ประเมินชั่วโมงแก้ป้ายจากเวลาที่จับได้ หากขาดคลาสให้ระบุช่องว่างและหารือกับทีมก่อนลดขอบเขต ห้ามตีความคลาสที่ไม่มีตัวอย่างว่าแม่นยำ 100%

งานวันนี้เพิ่มบันทึกการคัดเลือกข้อมูลในไฟล์นี้เท่านั้น ยังไม่ได้แก้สัญญาข้อมูลของทีม ดาวน์โหลดชุดเต็ม หรือประเมินประสิทธิภาพโมเดล

## สำรวจ TR1 ฉบับเต็มและเตรียม Experiment A/B

ตกลงทดลอง A ใช้ภาพไทยทั้งหมด และ B ใช้ภาพไทย 80% ร่วมกับภาพต่างประเทศ 20% ในชุดฝึก โดยเริ่มจาก TR1 ก่อน ทั้งสองการทดลองต้องใช้จำนวนภาพรวม งบการฝึก รุ่นเริ่มต้น และชุดประเมินเดียวกัน พยายามรักษาสัดส่วนคลาสให้ใกล้กัน รายงานจำนวนภาพและกรอบจริงของแต่ละคลาสด้วย

**TR1 ทั้งชุดยังใช้แทน A ไม่ได้** เพราะผู้วิจัยระบุว่าผสมตัวอย่าง Bus จากอีกแหล่ง ต้องตรวจที่มาถึงระดับไฟล์ แยกภาพที่ยืนยันประเทศไม่ได้ออกก่อน ห้ามสรุปประเทศจากชื่อไฟล์อย่างเดียว จัด Validation และ Test จากกล้องไทยที่แยกกันและไม่เคยใช้ฝึก เลือกค่าตั้งจาก Validation เท่านั้น

### วิธีตรวจซ้ำ

1. วาง ZIP จากลิงก์ TR1 ด้านบนที่ `data/raw/Thai_vehicle_classification_dataset_TR1.zip` ไฟล์ที่ตรวจมี SHA-256 `43c2c75f378886254058478ca2d3114c74609ae9803490730a13519814b01d9d` เป็นค่าอ้างอิงจากไฟล์ที่ดาวน์โหลดเอง
2. จากโฟลเดอร์โปรเจกต์ ใช้ Python 3.11 ขึ้นไปที่มี Pillow และ PyYAML รัน `python scripts/audit_tr1.py` สคริปต์อ่าน ZIP ตรวจ CRC แยกภาพและป้ายไว้ใน `data/raw/TR1/` ตรวจการเปิดภาพและกรอบ แล้วเขียนรายงานใน `data/reports/tr1/` หากพบไฟล์ที่เนื้อหาต่างจาก ZIP สคริปต์จะหยุดเพื่อป้องกันการทับงานแก้ป้าย
3. เปิด `data/reports/tr1/index.html` ในเบราว์เซอร์ เลือกคลาสหรือกล้องแล้วใช้ลูกศรเลื่อนภาพ สลับแสดงกรอบเพื่อตรวจป้ายที่ขาดหรือผิด ตัวกรองคลาสเลือกภาพที่มีคลาสนั้นและแสดงกรอบทุกคลาสในภาพ ใช้ `images.csv` ตรวจรายภาพและ `summary.json` ตรวจจำนวนรวม

**ไฟล์งาน** เพิ่ม `scripts/audit_tr1.py` สำหรับตรวจและสรุปข้อมูล, `scripts/tr1_viewer.html` เป็นแม่แบบตัวดูภาพ, `.gitignore` กันข้อมูลและรายงานในเครื่องออกจาก Git และอัปเดตบันทึกนี้ ภาพและป้ายต้นฉบับยังใช้ชื่อและรหัสเดิม เส้นทางใน traffic.yaml เป็นของผู้จัดทำ ต้องสร้างการตั้งค่าแยกก่อนฝึก

### ผลจากการตรวจครบทุกไฟล์

- ZIP ผ่าน CRC ทุกรายการ ข้าม AppleDouble สองไฟล์ ภาพจริง 9,333 ภาพเปิดได้ทั้งหมด แบ่งเป็น Train 7,466, Valid 1,400 และ Test 467 ภาพ พบ 29,474 กรอบ ไม่พบกรอบเกินขอบภาพที่ค่าคลาดเคลื่อน 0.00001
- เหลือ 9,252 เนื้อหาภาพที่ไม่ซ้ำเมื่อเทียบ SHA-256 ทั้งไฟล์ พบภาพซ้ำ 81 คู่ (71 คู่ใน Train และ 10 คู่ข้าม Train กับ Valid) ป้ายแต่ละคู่ตรงกันเมื่อไม่สนลำดับบรรทัด จัดกลุ่มภาพซ้ำก่อนแบ่งใหม่ วิธีนี้ยังไม่ตรวจเฟรมที่คล้ายกันหรือภาพบีบอัดซ้ำ
- ภาพขาดป้ายสามภาพและภาพป้ายว่างหนึ่งภาพที่ระบุข้างต้นมีรถทั้งสี่ภาพจากการเปิดดู ต้องกันออกหรือแก้ป้ายก่อนฝึก 6,678 ภาพระบุรหัสกล้องจากรูปแบบ camNN ไม่ได้
- ชื่อไฟล์ตัวเลขล้วน 3,627 ภาพมี 4,388 กรอบ ทุกกรอบเป็น Bus ในภาพ 010054.jpg มีรถอื่นที่ไม่ได้ตีกรอบ หากฝึกรวมโดยตรงโมเดลอาจเรียนรู้ว่ารถเหล่านั้นเป็นพื้นหลัง ส่วนอีก 5,706 ภาพมี Bus 540 กรอบ ยังต้องยืนยันแหล่งกำเนิดของแต่ละกลุ่ม
- ตรวจตัวอย่าง Train คลาสละ 30 กรอบของ bike, car และ bus โดยเลือกกรอบใหญ่และค่อนข้างสูงเพื่อช่วยดูชนิดรถ มีมอเตอร์ไซค์ใน bike และรถทรง MPV ใน car เช่น cam19_f8_frame2790.jpg ยังยืนยันไม่ได้ว่า bike ทั้งหมดเป็นมอเตอร์ไซค์หรือรถตู้ทั้งหมดถูกจัดอย่างไร ตัวอย่างนี้ไม่ใช้ประมาณความแม่นยำ

**งานถัดไป** ตรวจแหล่งที่มาและกำหนดเกณฑ์แยก Van กับ MPV ร่วมกับทีม ก่อนทำรายการภาพสำหรับ A/B ยังไม่มีการเปลี่ยนป้าย แบ่งชุดใหม่ หรือฝึกโมเดล

## EDA เปรียบเทียบ TR1 และ MIO-TCD Localization

**ใช้ MIO เป็นแหล่งคัดภาพเสริมสำหรับ B** โดยคุมชนิดรถและขนาดกรอบ เพราะถ้าสุ่มภาพโดยไม่ดูคลาส มีโอกาสได้รถยนต์มากและรถจักรยานยนต์น้อย ข้อมูล Train ของ TR1 ยังรวม Bus เสริม จึงไม่ใช่ตัวแทนของ A ที่ใช้ภาพไทยล้วน

### ข้อมูลและวิธีรัน

ดาวน์โหลด [TAR ต้นทาง](https://tcd.miovision.com/static/dataset/MIO-TCD-Localization.tar) จาก [Miovision](https://tcd.miovision.com/challenge/dataset.html) ภายใต้ [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) ไว้ใน `data/raw/MIO-TCD-Localization.tar` ขนาด 3,739,303,424 ไบต์ SHA-256 ที่คำนวณได้คือ `0801d0ee34e7fb211945cd5ef836551efadac3a1ec876b126608ec5fbe7fab64` ใช้ตรวจสำเนาในอนาคต README ใน TAR ระบุว่าไฟล์ your_result เป็นตัวอย่างสุ่ม จึงใช้เพียง gt_train.csv

1. หลังตรวจ TR1 ตามวิธีด้านบน รัน [python scripts/audit_mio.py](../scripts/audit_mio.py) เพื่อเปิด JPEG ทุกภาพจาก TAR โดยตรง เก็บขนาด ตำแหน่งใน TAR และ hash ใน `data/reports/mio/images.csv` พร้อมคัดลอก gt_train.csv
2. รัน [python scripts/compare_traffic.py](../scripts/compare_traffic.py) ด้วย pandas เพื่อสร้างตารางคลาส รายการกลุ่มซ้ำ กรอบที่ควรตรวจ และแกลเลอรี 44 ตัวอย่างใน `data/reports/comparison/` แต่ละภาพวาดเฉพาะกรอบเป้าหมายสำหรับตรวจชนิดรถ
3. เปิด [Notebook ที่รันแล้ว](../notebooks/01_tr1_vs_mio.ipynb) เพื่อดูกราฟและลองเปลี่ยนเงื่อนไขในสำเนา ใช้ pandas, matplotlib และ ipykernel ผลลัพธ์ใน Notebook เป็นสถิติรวม ไม่มีภาพต้นฉบับ รายงานและไฟล์ข้อมูลใน data อยู่เฉพาะในเครื่อง

### สิ่งที่ตรวจพบ

| ตัวชี้วัด | TR1 | MIO-TCD |
|---|---:|---:|
| ทุกชุดรวมกัน | 9,333 | 137,743 |
| Train ต้นฉบับ | 7,466 | 110,000 |
| ภาพ Train ที่มีกรอบ | 7,462 | 110,000 |
| ภาพ Train ไม่ซ้ำตามไบต์ | 7,395 | 99,365 |
| กรอบ Train | 24,053 | 351,549 |
| กรอบต่อภาพเฉลี่ยใน Train | 3.22 | 3.20 |
| มัธยฐานพื้นที่กรอบเทียบภาพ | 0.49% | 0.80% |

MIO เปิดได้ครบทั้งหมด มีขนาด 720×480 และ 342×228 พิกเซล ภาพ Test 27,743 ภาพไม่มีป้ายจริงในไฟล์แจก ไม่มี hash ตรงกับ TR1 พบกรอบ MIO ขอบตรงกัน 5 รายการที่ควรตรวจก่อนแปลงพิกัด การประมาณพื้นที่ MIO นับพิกเซลปลายทั้งสองด้าน ส่วน TR1 ใช้ขนาดสัมพัทธ์ที่ให้มา

**ภาพซ้ำ** ภายใน MIO Train มี 9,627 กลุ่มซ้ำ แบ่งเป็น 9,621 กลุ่มที่กรอบหรือป้ายต่างกัน ในนี้ 4,245 กลุ่มมีจำนวนกรอบรายคลาสไม่เท่ากัน และ 3,126 กลุ่มมีชุดชื่อคลาสต่างกัน เช่น 00044949 กับ 00059319 ภาพเดียวกันแต่คำตอบต่างกัน นอกจากนี้พบ 4,972 hash ร่วมระหว่าง Train กับ Test ของ MIO ตัวเลขทั้งหมดนับกลุ่มที่ซ้อนกันได้ ยังไม่ครอบคลุมเฟรมคล้ายหรือภาพบีบอัดซ้ำ

**ข้อเสนอสำหรับ B** ถ้ากันทุกสำเนาที่ซ้ำกับภาพอื่นและภาพที่มีขอบกรอบเท่ากันออกจากตัวเลือกชั่วคราว จะเหลือ 85,403 ภาพ รวมภาพที่มี work_van 6,203 ภาพ และ motorcycle 810 ภาพ ภาพหนึ่งมีหลายคลาสได้ ตรวจตัวอย่าง work_van พบทั้งภาพกลางคืน หิมะ และรถตู้ขนของ จึงต้องคัดช่วงกลางวันและตรวจความหมายของ Van ก่อน MIO มีกรอบ Bus มัธยฐาน 11.58% ของภาพ เทียบกับ 0.57% ใน TR1 ควรเลือกภาพโดยดูขนาดกรอบร่วมกับคลาส

ยังไม่ได้ลบหรือรวมข้อมูล ยังไม่มีผล A/B งานถัดไปคือยืนยันแหล่งภาพไทย แบ่งกล้อง และทำเกณฑ์ Van ให้ตรงกันทั้งสองกลุ่มก่อนเลือกภาพต่างประเทศ 20% โดยคงจำนวนภาพฝึกและชุดประเมินไทยเท่ากัน

## Combined EDA and visual review

### TR1 annotation quality audit across all seven labels

**Main finding.** At least one clearly visible vehicle had no box in 33 of 54 sampled training frames. Another 20 frames had possible omissions involving distant, cropped or obscured traffic. One had no obvious omission. This screening uses the project's full-frame detection goal. Upstream exclusions for distance, parking or lanes are unknown. The counts are frames, not numbers of missed vehicles.

| Group | Frames | Original boxes | Clear omission | Possible | None seen |
|---|---:|---:|---:|---:|---:|
| cam13 | 7 | 56 | 0 | 6 | 1 |
| cam16 | 7 | 31 | 3 | 4 | 0 |
| cam18 | 7 | 46 | 5 | 2 | 0 |
| cam19 | 7 | 49 | 4 | 3 | 0 |
| cam20 | 7 | 100 | 4 | 3 | 0 |
| cam23 | 7 | 47 | 5 | 2 | 0 |
| Unknown camera, nonnumeric filename | 7 | 17 | 7 | 0 | 0 |
| Numeric filename, bus only | 5 | 5 | 5 | 0 | 0 |

One visual pass covered full-frame overview sheets and enlarged crops of every original box, with selected close-ups checked again. A consistent label looks plausible. Uncertain means insufficient detail or an ambiguous body style. Neither category establishes ground truth. Geometry flags cover potential clipping, occlusion and localization issues, overlap the other columns and require a second look.

| Source | Boxes | Consistent | Uncertain | Likely mismatch | Geometry flags |
|---|---:|---:|---:|---:|---:|
| car | 164 | 111 | 52 | 1 | 15 |
| bus | 17 | 10 | 7 | 0 | 6 |
| taxi | 19 | 12 | 7 | 0 | 5 |
| bike | 36 | 27 | 9 | 0 | 2 |
| pickup | 75 | 42 | 33 | 0 | 14 |
| truck | 29 | 19 | 9 | 1 | 4 |
| trailer | 11 | 7 | 4 | 0 | 4 |
| Total | 351 | 228 | 121 | 2 | 50 |

**Sampling.** Seed 20261222. Select without replacement in original class order, one eligible frame per class per named camera, then one per class from nonnumeric files without camera IDs, then five numeric bus frames. Exclude the earlier four deliberately flagged frames, files with audit flags, and hashes shared with another split. Keep one representative per identical training hash. Different frames may share a scene. Sampling favors rare labels and excludes missing or empty label files. These figures cannot estimate a dataset-wide error rate.

**Reproduction.** Run `python scripts/review_tr1.py` after the original TR1 audit. The script joins the fixed sample to the recorded visual decisions in `config/ml/tr1-frame-review.csv` and `config/ml/tr1-box-review.csv`. It checks the source labels and renders `scripts/tr1_quality.html` into `data/reports/tr1/quality/index.html` with local images embedded. The same folder contains sample.csv, boxes.csv, classes.csv and groups.csv. Re-running replays the human-readable findings. It does not infer new labels. Verified identical resampling and Chrome rendering, frame navigation, filters and zoom.

**Next.** Check box 33 (truck) and 137 (car) as possible pickups. Define which lanes, parked vehicles, distances and truncations count before redrawing omissions. Review the unknown-source frames separately and verify provenance before admitting them to the Thai pool. Keep bus-only images out of full-frame training until remaining targets are annotated or masked appropriately. No labels or splits were modified.

### TR1 bike screening

**Four-frame follow-up.** Reviewed all 22 original boxes in the four flagged training images. Twelve class labels look consistent, four have proposed changes (three bike to Pickup and one bus to Van), and six need review. Two of those six clearly show four-wheelers under bike but the target class remains uncertain. A possible cyclist remains unresolved. Marked 81 candidate omissions, including distant or partially visible objects, for verification. These are approximate regions, not confirmed counts. Hold all four frames pending review. No raw labels or split files changed.

Local outputs under `data/reports/tr1/bike_review/` include `full_review.py` (review decisions and report generator), `full_review.csv` (one row per source box or candidate, pixel coordinates) and `full_review.html` (interactive full frames with filters). Run the generator from the project root with the original images, labels and flagged.csv available.

Screened 2,217 original training boxes in 1,582 images using six contact sheets. MobileNetV3 Large (torchvision ImageNet weights) ranked crops by summed tandem and mountain bike scores for visual review of the top 60. Scores do not establish vehicle type. The full frame of `cam19_f4_frame11280.jpg` suggests a cyclist on the left service road (label line 8). Five other bike boxes show four-wheelers. See `data/reports/tr1/bike_review/flagged.csv` for the six review candidates and `index.csv` for source references. This is a lower bound on concerns. 410 boxes have a shorter side below 32 pixels. Review uncertain cases before mapping bike to Motorcycle. No source changes or validation/test screening.

### Family car and van decision

The ML plan, notebook Section 6 and `config/ml/classes.json` use the overall profile to distinguish family cars with a projecting hood (Car, MIO `00000898`) from boxy vans with a short front and a high, long roof (Van, MIO `00001540`). Both can have side windows. Hold unclear frames for review. Original labels remain unchanged.

### Covered pickup decision

The ML plan, notebook Section 6 and `config/ml/classes.json` classify a covered pickup as Pickup when the cab and bed are clearly distinct. Hold ambiguous frames for review. The middle TR1 pickup in Section 5 (`cam20_f6_frame4830.jpg`) illustrates this rule. Source annotations remain unchanged.

### MIO motorized_vehicle review

The ML plan, notebook Section 6 and `config/ml/classes.json` now require full-frame review of this label. Relabel recognizable targets and withhold the whole frame from training if any such vehicle remains unidentified. The rule is recorded pending image review. Original annotations remain unchanged.

### Truck counting decision

The ML plan, notebook Section 6 and `config/ml/classes.json` record one Truck per crossing for a tractor with its attached trailer. Redraw trailer-only boxes around the entire connected vehicle when clearly visible. Hold unclear or incomplete frames for review. No source boxes or runtime counting logic changed.

### Van subtype decision

Section 6 of the notebook and the ML plan group cargo and passenger vans under Van. The partial configuration in `config/ml/classes.json` defines optional metadata for each van box. Keep the six detection targets unchanged. The first visual annotations in `config/ml/van-subtypes.csv` use the original MIO training IDs and pixel coordinates. Read IDs as strings. The white panel van is marked cargo and the windowed MAXI TAXI is marked passenger based on appearance. The second van in the first frame remains unknown. Never infer cargo from work_van alone. Remaining boxes still need review. Subtypes are manual annotations for future analysis.

The [English notebook](../notebooks/01_tr1_vs_mio.ipynb) now includes the original EDA, 54 annotated crops across 18 source labels and a draft six-class mapping. All 12 code cells ran successfully. This log records the review. Raw labels are unchanged. Next, check full frames for ambiguous vehicles, verify bus provenance and agree on Van and Truck rules before conversion.

### TR1 taxi mapping

The ML plan, notebook Section 6 and `config/ml/classes.json` map every TR1 taxi box to Car once. `config/ml/tr1-taxi-tags.csv` preserves the taxi tag, original split, image, one-based label line and normalized YOLO coordinates. Per-image counts match the audit across 1,351 images and 1,605 boxes (1,257 train, 257 valid, 91 test). These are source labels, not visually verified identities. Raw files remain unchanged. Preserve tags through future conversion and review bike labels next.

### TR1 bike and repeated-frame decisions

The ML plan and notebook Sections 6 and 7 record the bike rule and sampling policy. Keep informative views of a vehicle and thin near-identical frames within camera groups. config/ml/classes.json now requires confirmed motorcycles, frame checks before excluding bicycles, correction of identifiable mislabeled targets in a copy and holding unresolved frames. The local data/reports/tr1/bike_review/bike_queue.csv matches all 2,217 training bike boxes by image and line. It records the four-frame follow-up (nine boxes) separately from 36 sample audit checks. Complete full-frame checks before conversion. No source edits or splits. Decide small-object and occlusion criteria before cleaning.

### Visibility and counting line

The ML plan and notebook Section 7 record full-frame review and counting line placement. config/ml/classes.json records the visibility rule. Recheck below roughly half visible and hold unresolved frames. No fixed pixel cutoff. Keep the existing trailer exception. No labels or video settings changed. Next, settle parked and adjacent-road vehicles before correcting copies and choose lines on actual clips.

### Parked vehicles and adjacent roads

The ML plan, notebook Section 7 and config/ml/classes.json apply the same visibility rules to all six classes across the frame, including parked vehicles and adjacent roads. ML supplies detections and track IDs. Pipeline owns line placement and target-road crossing counts. Policy only. Review missing boxes in working copies next. Original labels remain unchanged.

### Working annotation copies and detector screening

Run after the source audits and TR1 quality review from the project root. Run `python scripts/screen_tr1.py` (torch, torchvision, OpenCV and NumPy), then `python scripts/prepare_review.py` and `python scripts/view_drafts.py`. The last script uses `scripts/tr1_drafts.html`. Open `data/working/review/index.html` locally. Keep the raw image directory in place. All output is for review only.

- TR1 Train excluded 71 duplicate copies, 10 reserved overlaps, 3 missing annotations and 1 empty annotation. The remaining 7,381 images were screened by torchvision SSDLite320 MobileNetV3 Large COCO_V1 at 320 square. Candidate categories were bicycle, car, motorcycle, bus and truck. No separate Van or Pickup. Predictions at score >= 0.50 with best IoU < 0.25 against original boxes generated 217 proposals across 211 frames. At this threshold 6,892 images had no vehicle proposal above threshold before overlap filtering. Only 2 of 33 prior clear-omission sample frames were flagged. This is a frame-level diagnostic on a targeted sample. The flagged location may differ from the earlier observation. Never use a negative screen to approve a frame.
- `config/ml/tr1-four-frame-review.csv` preserves previous full-frame decisions. Applied three bike-to-Pickup and one bus-to-Van corrections in the draft. `config/ml/tr1-additions.csv` records nine new manual boxes across six frames including five vans of unknown subtype. Keep those frames on hold. Raw images and labels are untouched. TR1 draft coordinates are normalized xyxy. Line numbers refer to original per-image files. 6,512 retained frames have review flags and 869 remain unverified. The viewer separates draft boxes from detector proposals and rough prior omissions.
- MIO Train received structural filtering and provisional mapping only. Excluded 24,597 images with repeated hashes or invalid geometry. Of the remaining 85,403 images, 20,374 require explicit vehicle or articulated-truck checks and 65,029 remain unverified. Keep source IDs as strings and original pixel xyxy coordinates. Line numbers refer to gt_train.csv.
- `tests/ml/test_review_exports.py` passed all three local checks for pool integrity, screening coverage and draft changes. Chrome loaded the first original image and 7,381 entries. No training approvals or split changes. Next, review daytime provenance, unmatched boxes and unflagged omissions. Compare a higher-resolution detector on the reviewed frames before scaling. Recheck uncertain classes and box extents manually before export.

### Detector comparison on the original 54 TR1 Train audit frames

Use the local environment under `data/tools/yoloenv` with system torch and Ultralytics 8.4.254. The YOLO11n and YOLO11s COCO weights came from the Ultralytics assets v8.3.0 release under `data/tools/yolo`. Run `scripts/benchmark_tr1.py`, `scripts/benchmark_charts.py`, then `scripts/benchmark_report.py` with Python. The report uses `scripts/benchmark_tr1.html` and checks the 168 visual decisions in `config/ml/tr1-benchmark-review.csv` against the original candidate order, labels, files and coordinates. Recheck changed predictions before updating decisions. Outputs under `data/reports/tr1/benchmark` include versions and hashes, per-model predictions, charts, frame timings, summary and a local comparison viewer. Chrome loaded 54 choices and three original-size canvases.

All 54 image and label hashes matched the earlier audit (351 source boxes). One CPU pass per model, five Torch threads, batch one, four warm-up calls. Timings include resizing, prediction and result conversion from decoded BGR, excluding disk, decode, comparison and display. SSDLite320 used direct square resize (full decode this time), YOLO used 640 square letterboxing. Model-native suppression, same five vehicle categories, score >= 0.50, class-agnostic best source IoU < 0.25. Comparison covers these operating settings. Timing has run-to-run variation.

| Model | Alert frames / 54 | Alert frames / 33 clear | Visually supported / 33 clear | All alerts | Visible vehicle | Uncertain | Redundant | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SSDLite | 2 | 2 | 2 | 2 | 2 | 0 | 0 | 58.23 |
| YOLO11n | 28 | 23 | 23 | 62 | 59 | 3 | 0 | 52.68 |
| YOLO11s | 32 | 24 | 23 | 104 | 86 | 16 | 2 | 155.13 |

Visual review of candidate crops with source overlays identified a repeated cab on frame 45 and a partial detection of the annotated trailer on frame 49. Visible denotes a plausible unboxed vehicle regardless of class or suitability for training. Frame agreement can involve a different vehicle than the audit example. The sample has incomplete annotations, so these results cannot establish precision, recall or mAP. The two YOLO runs cover 26 distinct clear frames combined. On the 21 clear frames with known cameras, YOLO11n covers 14 and YOLO11s covers 11. The three extra clear frames unique to YOLO11s are supplemental numeric files. Prioritize YOLO11n for initial triage and YOLO11s for additional boxes where useful. Review misses manually and verify labels independently. No training, source edits or approval of frames.

### Original TR1 labels in the comparison viewer

scripts/benchmark_report.py now exports source class names alongside the audited coordinates. scripts/benchmark_tr1.html renders a separate original panel and an original-only toggle. Rebuilt data/reports/tr1/benchmark/index.html and tested both views in Chrome. All 351 labels across 54 frames match the raw TR1 class order. No prediction or source changes.

### Source label spot check before a baseline

Local data/reports/tr1/spot/check.py sampled two retained Train frames per known camera (seed 20261223), excluding previous audit, four-frame review and manual additions. In review.csv, visual crop screening plus wider context on 12 difficult boxes found 45 consistent and 28 uncertain original classes among 73 boxes in 12 images. No definite class mismatch. Check the trailer boundaries and overlapping cars before relying on those boxes. All seven original labels occurred but only one bus. No new omission search, corrections or training approvals. Use a small verified evaluation set and iterate on training data after baseline error analysis.

### Second source label spot check

Local data/reports/tr1/spot2/check.py sampled two new retained Train frames per known camera (seed 20261224, 1,949 eligible), excluding prior reviewed frames. chart.py generated the review.csv decisions and uncertain.jpg sheet. Screened 78 original boxes across 12 frames, with extra context for 12 boxes. 42 appeared consistent and 36 were uncertain. No definite mismatch identified. All seven labels occurred. No original edits or missing-object checks. Keep ambiguous labels open for review.

### TR1 camera split v1 and independent review queue

Run `python scripts/split_tr1.py` after the TR1 audit. The script freezes config/ml/data-manifest.csv, splits.csv and tr1-gt-queue.csv. ml/data.py validates camera, sequence and content ownership. tests/ml/test_data.py exercises leaks, unknown cameras and the separate review pool. Six tests passed and a repeat build preserved membership. All original files stay in place.

Train candidates use original Train only, cam13 (165), cam16 (418), cam18 (190), cam23 (455). The entire cam20 group belongs to validation and cam19 to test. Only their original valid (66) and test (56) frames respectively enter review. These two cameras support separate daytime review pools from two sequence IDs each without reusing the Train-only detector screening images. Both camera views occurred in prior Train exploratory work. The test frames are held out from fitting and tuning, but this is not a claim of completely unseen camera views during project design. The original folder names are provenance. Use this manifest exclusively for both experiments and never use the old combined review exports as the training list.

Of 9,333 TR1 files, 6,678 have no explicit camera, 1,294 are held for camera and upstream boundaries, eight are from the cam13_f11 night sequence and three lack annotations. The remaining 1,350 have unique SHA-256 values. A local 256-bit difference-hash screen across active splits found minimum Hamming distance 88, which cannot rule out all transformed footage. Camera and recording identities are inferred from filenames. Ground truth is pending for all 122 evaluation images. The local data/working/tr1-camera-v1 folder has inventory.csv, train_candidates.csv, summary.json with original class counts, val/images and test/images with verified unlabeled copies, and review_status.csv preserved on reruns. Queue ordering alternates sequences and spreads frames through each timeline. Review validation first, then independently annotate and lock test before final evaluation. Check six-class coverage, daylight, usage rights and unresolved training annotations before training. Keep MIO separate for B training only.

### Validation annotation pilot

Run `python scripts/annotate_tr1.py` with Pillow and Tk. This local editor opens only the first five cam20 validation images in priority order and verifies their SHA-256. The user selected AI-assisted drafting for this pilot. The assistant visually estimated boxes from unlabeled images and detail crops without source labels or detector predictions. Keep this provenance separate from blind human review. The initial drafts in data/working/tr1-camera-v1/val/ai_initial are preserved separately from editable val/review JSONs. Pixel coordinates use [left, top, right, bottom] at original resolution. Tags retain taxi and Van subtype. Unsure is a review flag outside the six classes. review_status.csv tracks draft, hold or reviewed. The five drafts contain 29, 33, 23, 30 and 22 proposals respectively, including 16, 11, 9, 14 and 10 unsure. No image has human sign-off. All 61 remaining validation and 56 test entries are pending. val/first-three.png illustrates the opening review.

Click to select, press 1–7 to relabel, Shift-drag to redraw a selected box, or drag to add. Tag cycles Car or Van metadata. Use Delete, Ctrl+Z, wheel zoom, right-drag pan and Space to toggle overlays. Edits autosave and reset sign-off. The local GUI smoke test exercised five loads, refusal of unresolved review, redraw, undo, relabel and reload using temporary outputs. Review every proposal, check for missing vehicles across all roads, hold unresolved frames and confirm individually before metric use. Keep Test blind.

### Click-through validation review

scripts/annotate_tr1.py now zooms to the next unchecked box. Accept or a class button records class_reviewer in val/review JSON and updates val/class_confirmations.csv. Skip leaves the box open. Redraw resets its decision. Reviewers can use Full image, Hold and Confirm review without typing. The local reviewer defaults to MasterDobby. The first seven classes in frame 1 were confirmed in chat. The full frame remains a draft pending geometry, completeness and remaining classes. Temporary-copy tests passed for accept, skip, class selection, undo, resume and frame confirmation.
