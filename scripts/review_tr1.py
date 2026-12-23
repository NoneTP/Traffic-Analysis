"""Reproduce the stratified TR1 training review. Run after audit_tr1.py."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import csv
import random
import json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/raw/TR1/train'
OUT = ROOT / 'data/reports/tr1/quality'
CLASSES = 'car bus taxi bike pickup truck trailer'.split()
SEED = 20261222
PREVIOUS = {'f9_frame6500.jpg','cam23_f4_frame7770.jpg','f6_frame6450.jpg','cam19_f4_frame11280.jpg'}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample():
    rng = random.Random(SEED)
    all_rows = read(OUT.parent / 'images.csv')
    skip = {r['sha256'] for r in all_rows if r['split'] != 'train' or r['file'] in PREVIOUS}
    pool = {}
    for r in sorted(all_rows, key=lambda x:x['file']):
        if r['split'] == 'train' and not r['flags'] and r['sha256'] not in skip:
            r['group'] = 'numeric' if Path(r['file']).stem.isdigit() else r['camera']
            pool.setdefault(r['sha256'], r)
    chosen, boxes = [], []
    groups = ['cam13','cam16','cam18','cam19','cam20','cam23','unknown','numeric']
    for g in groups:
        for focus in (CLASSES if g != 'numeric' else ['bus']*5):
            candidates = [r for r in pool.values() if r['group']==g and int(r[focus])]
            r = rng.choice(candidates)
            pool.pop(r['sha256'])
            file = r['file']
            assert sha256((BASE/'images'/file).read_bytes()).hexdigest()==r['sha256']
            txt = (BASE/'labels'/Path(file).with_suffix('.txt')).read_bytes()
            n = len(chosen)+1
            chosen.append(dict(frame=n,group=g,focus=focus,file=file,sha256=r['sha256'],
                               annotation_hash=sha256(txt).hexdigest(),eligible=len(candidates)))
            W,H = int(r['width']),int(r['height'])
            seen = Counter()
            for line, text in enumerate(txt.decode('utf-8-sig').splitlines(),1):
                if not text.strip():
                    continue
                k,x,y,w,h = map(float,text.split())
                label = CLASSES[int(k)]
                seen[label]+=1
                boxes.append(dict(id=len(boxes)+1,frame=n,file=file,line=line,label=label,
                                  x1=round((x-w/2)*W),y1=round((y-h/2)*H),
                                  x2=round((x+w/2)*W),y2=round((y+h/2)*H)))
            assert all(seen[k]==int(r[k]) for k in CLASSES)
    assert len(chosen)==len({r['sha256'] for r in chosen})==54
    return chosen,boxes


def join_review(frames, boxes):
    """Refuse to attach visual decisions to different files or edited labels."""
    cfg = ROOT / 'config/ml'
    fr = read(cfg/'tr1-frame-review.csv')
    br = read(cfg/'tr1-box-review.csv')
    assert len(fr)==len(frames) and len(br)==len(boxes)
    for current, audit in zip(frames,fr):
        assert all(current[key]==audit[key] for key in ('file','annotation_hash'))
        assert audit['omission_signal'] in ('clear','possible','none')
        current.update(audit)
    for b, audit in zip(boxes,br):
        assert all(str(b[key])==audit[key] for key in ('file','line','label'))
        assert audit['visual_check'] in ('consistent','uncertain','likely_mismatch')
        b.update(audit)
        assert 0<=b['x1']<b['x2']<=1920 and 0<=b['y1']<b['y2']<=1088
    for f in frames:
        sub=[b for b in boxes if b['frame']==f['frame']]
        f['box_count']=len(sub)
        f['class_flags']=sum(b['visual_check']!='consistent' for b in sub)
        f['geometry_flags']=sum(bool(b['geometry_review']) for b in sub)


def summarize(frames,boxes):
    summary=[]
    for label in CLASSES:
        sub=[b for b in boxes if b['label']==label]
        counts=Counter(b['visual_check'] for b in sub)
        summary.append(dict(label=label,frames=len({b['frame'] for b in sub}),boxes=len(sub),
                            consistent=counts['consistent'],uncertain=counts['uncertain'],
                            likely_mismatch=counts['likely_mismatch'],
                            geometry_flags=sum(bool(b['geometry_review']) for b in sub)))
    write('classes.csv',summary)
    groups=[]
    for g in dict.fromkeys(f['group'] for f in frames):
        sub=[f for f in frames if f['group']==g]
        counts=Counter(f['omission_signal'] for f in sub)
        groups.append(dict(group=g,frames=len(sub),boxes=sum(f['box_count'] for f in sub),
                           clear=counts['clear'],possible=counts['possible'],none=counts['none']))
    write('groups.csv',groups)
    return summary,groups


def render(frames,boxes,summary,groups):
    from base64 import b64encode
    from PIL import Image
    for f in frames:
        path=BASE/'images'/f['file']
        with Image.open(path) as im:
            f['width'],f['height']=im.size
        f['src']='data:image/jpeg;base64,'+b64encode(path.read_bytes()).decode('ascii')
    data=json.dumps(dict(frames=frames,boxes=boxes,classes=summary,groups=groups,seed=SEED))
    template=Path(__file__).with_name('tr1_quality.html').read_text(encoding='utf-8')
    (OUT/'index.html').write_text(template.replace('__AUDIT__',data),encoding='utf-8')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    frames,boxes=sample()
    join_review(frames,boxes)
    write('sample.csv',frames)
    write('boxes.csv',boxes)
    summary,groups=summarize(frames,boxes)
    render(frames,boxes,summary,groups)
    print(Counter(b['visual_check'] for b in boxes))
    print(Counter(f['omission_signal'] for f in frames))
