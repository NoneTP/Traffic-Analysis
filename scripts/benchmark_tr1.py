"""Recheck the fixed TR1 audit frames with three pretrained CPU detectors."""
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
from prepare_review import BASE, TR, read, iou

os.environ['YOLO_CONFIG_DIR'] = str(BASE/'data/tools/yolo')
import ultralytics
from ultralytics import YOLO

OUT = TR/'benchmark'
SAMPLE = list(read(TR/'quality/sample.csv'))
RAW = BASE/'data/raw/TR1/train'
CLASSES = {'bicycle','car','motorcycle','bus','truck'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load():
    frames = []
    for row in SAMPLE:
        name = row['file']
        data = (RAW/'images'/name).read_bytes()
        labels = (RAW/'labels'/Path(name).with_suffix('.txt')).read_bytes()
        assert digest(data)==row['sha256'] and digest(labels)==row['annotation_hash']
        boxes = []
        for line in labels.splitlines():
            _,x,y,w,h = map(float,line.split())
            boxes.append([x-w/2,y-h/2,x+w/2,y+h/2])
        frames.append((cv2.imdecode(np.frombuffer(data,np.uint8),1),boxes))
    assert len(frames)==54 and sum(len(b) for _,b in frames)==351
    return frames


def predictor(name):
    if name=='SSDLite':
        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        net = ssdlite320_mobilenet_v3_large(weights=weights).eval()
        def predict(im):
            im = cv2.resize(im,(320,320),interpolation=cv2.INTER_AREA)
            tensor = torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1).float()/255
            out = net([tensor])[0]
            return [(weights.meta['categories'][k],s,b) for k,s,b in zip(
                out['labels'].tolist(),out['scores'].tolist(),(out['boxes']/320).tolist())]
    else:
        net = YOLO(BASE/'data/tools/yolo'/f'{name.lower()}.pt')
        def predict(im):
            out = net.predict(im,device='cpu',imgsz=640,rect=False,conf=0.49,verbose=False)[0]
            return [(out.names[int(k)],s,b) for k,s,b in zip(
                out.boxes.cls.tolist(),out.boxes.conf.tolist(),out.boxes.xyxyn.tolist())]
    return predict


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    frames = load()
    cv2.setNumThreads(1)
    info = dict(torch=str(torch.__version__),torchvision=torchvision.__version__,
                ultralytics=ultralytics.__version__,opencv=cv2.__version__,
                weights={p.name:digest(p.read_bytes()) for p in (BASE/'data/tools/yolo').glob('*.pt')})
    (OUT/'versions.json').write_text(json.dumps(info,indent=2))
    for model in ('SSDLite','YOLO11n','YOLO11s'):
        predict = predictor(model)
        torch.set_num_threads(5)
        predict(frames[0][0])
        torch.set_num_threads(5)
        cv2.setNumThreads(1)
        for im,_ in frames[:3]:
            predict(im)
        assert torch.get_num_threads()==5
        results = []
        for row,(im,boxes) in zip(SAMPLE,frames):
            start = perf_counter()
            detections = predict(im)
            elapsed = (perf_counter()-start)*1000
            preds = []
            for label,score,xy in detections:
                if label not in CLASSES or score<0.5:
                    continue
                overlap = max(iou(xy,b) for b in boxes)
                preds.append(dict(label=label,score=score,box=xy,iou=overlap,flag=overlap<0.25))
            results.append(dict(frame=int(row['frame']),file=row['file'],ms=elapsed,predictions=preds))
        (OUT/f'{model}.json').write_text(json.dumps(results))
        print(model,sum(p['flag'] for r in results for p in r['predictions']),
              np.mean([r['ms'] for r in results]),flush=True)


if __name__=='__main__':
    run()

