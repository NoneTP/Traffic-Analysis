"""Rank TR1 Train omissions only. The detector does not decide ground truth."""
import csv
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large,
)

OUT = Path('data/reports/tr1')
WEIGHTS = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1


@torch.inference_mode()
def run():
    torch.set_num_threads(5)
    cv2.setNumThreads(1)
    model = ssdlite320_mobilenet_v3_large(weights=WEIGHTS).eval()
    with (OUT / 'images.csv').open() as f:
        rows = list(csv.DictReader(f))
    reserved = {r['sha256'] for r in rows if r['split'] != 'train'}
    unique = {}
    for r in rows:
        if not r['flags'] and r['sha256'] not in reserved:
            unique.setdefault(r['sha256'], r)
    rows = sorted(unique.values(), key=lambda r: r['file'].split('.')[0].isdigit())
    archive = next(Path('data/raw').glob('*TR1.zip'))
    with zipfile.ZipFile(archive) as z, (OUT / 'ssdlite.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow('file,label,score,x1,y1,x2,y2'.split(','))
        for start in range(0, len(rows), 12):
            batch = rows[start:start+12]
            images = []
            for r in batch:
                raw = z.read(f"{archive.stem}/train/images/{r['file']}")
                im = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
                im = cv2.resize(im,(320,320),interpolation=cv2.INTER_AREA)
                images.append(torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1).float()/255)
            for r, result in zip(batch,model(images)):
                count = 0
                for label, score, box in zip(result['labels'],result['scores'],result['boxes']):
                    if int(label) in (2,3,4,6,8) and score >= 0.5:
                        w.writerow([r['file'],WEIGHTS.meta['categories'][int(label)],round(float(score),5),
                                    *[round(v/320,6) for v in box.tolist()]])
                        count += 1
                if not count:
                    w.writerow([r['file'],'',0,'','','',''])
            f.flush()
            if start%600 == 0:
                print(start,len(rows),flush=True)


if __name__ == '__main__':
    run()
