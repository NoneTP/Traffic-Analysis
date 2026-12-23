"""Build non-training annotation copies from local audits. Never modify raw data."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

BASE = Path(__file__).resolve().parents[1]
REPORTS = BASE / 'data/reports'
OUT = BASE / 'data/working/review'
TR = REPORTS / 'tr1'
COORDS = ['x1','y1','x2','y2']
TR_NAMES = 'car bus taxi bike pickup truck trailer'.split()
TARGET = dict(car='Car', taxi='Car', bus='Bus', truck='Truck', pickup='Pickup',
              pickup_truck='Pickup', motorcycle='Motorcycle', work_van='Van',
              single_unit_truck='Truck', articulated_truck='Truck')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def write(path, fields, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(fields.split())
        writer.writerows(rows)


def iou(a, b):
    w = max(0,min(a[2],b[2])-max(a[0],b[0]))
    h = max(0,min(a[3],b[3])-max(a[1],b[1]))
    areas = sum((c[2]-c[0])*(c[3]-c[1]) for c in (a,b))
    return w*h / max(areas-w*h,1e-12)


def tr1():
    rows = list(read(TR/'images.csv'))
    reserved = {r['sha256'] for r in rows if r['split']!='train'}
    audited = {r['file']:r for r in read(TR/'quality/sample.csv')}
    checks = {(r['file'],int(r['line'])):r for r in read(BASE/'config/ml/tr1-box-review.csv')}
    additions = defaultdict(list)
    for row in read(BASE/'config/ml/tr1-additions.csv'):
        additions[row['file']].append(row)
    detail = {(r['file'],int(r['line'])):r for r in read(BASE/'config/ml/tr1-four-frame-review.csv') if r['line']}
    predictions = defaultdict(list)
    for d in read(TR/'ssdlite.csv'):
        predictions[d['file']].append(d)
    seen, frames, boxes, proposals = {}, [], [], []
    archive = BASE/'data/raw/Thai_vehicle_classification_dataset_TR1.zip'
    with ZipFile(archive) as z:
        for r in rows:
            if r['split']!='train':
                continue
            name, sha = r['file'], r['sha256']
            if r['flags'] or sha in reserved or sha in seen:
                reason = r['flags'] or ('reserved_overlap' if sha in reserved else 'duplicate')
                frames.append([name,sha,r['camera'],'exclude',reason,seen.get(sha,''),'skipped'])
                continue
            seen[sha] = name
            flags = set()
            if r['camera']=='unknown':
                flags.add('verify_source')
            if name in audited and audited[name]['omission_signal'] != 'none':
                flags.add('audit_'+audited[name]['omission_signal'])
            raw = z.read(f"{archive.stem}/train/labels/{Path(name).stem}.txt")
            locations = []
            for line, record in enumerate(raw.decode().splitlines(),1):
                idx,x,y,w,h = map(float,record.split())
                label = TR_NAMES[int(idx)]
                xy = [x-w/2,y-h/2,x+w/2,y+h/2]
                if min(xy)<-1e-5 or max(xy)>1.00001 or min(w,h)<=0:
                    flags.add('geometry')
                locations.append(xy)
                target = TARGET.get(label,'')
                action = 'mapped' if target else 'review'
                if label in ('bike','trailer'):
                    flags.add(label)
                audit = checks.get((name,line))
                if audit:
                    assert audit['label']==label
                    if audit['visual_check']!='consistent' or audit['geometry_review']:
                        flags.add('audit_box_review')
                        action, target = 'review',''
                check = detail.get((name,line))
                if check:
                    assert check['original']==label
                    flags.add('full_review_hold')
                    action = check['action']
                    target = check['proposal'] if action in ('keep','change') else ''
                tag = 'taxi' if label=='taxi' else ('unknown' if target=='Van' else '')
                boxes.append([name,line,label,target,tag,action,*[round(v,8) for v in xy]])
            assert len(locations)==sum(int(r[key]) for key in TR_NAMES)
            for extra in additions.get(name,[]):
                xy = [int(extra[k])/int(r[dim]) for k,dim in zip(COORDS,['width','height']*2)]
                assert 0<=xy[0]<xy[2]<=1 and 0<=xy[1]<xy[3]<=1
                assert max(iou(xy,b) for b in locations)<0.25
                flags.add('additional_review')
                boxes.append([name,'','',extra['target'],extra['subtype'],'add',*xy])
            status = 'pending'
            for d in predictions[name]:
                status = 'no_vehicle_at_threshold'
                if not d['label']:
                    continue
                status = 'screened'
                xy = [float(d[k]) for k in COORDS]
                best = max(iou(xy,b) for b in locations)
                if best<0.25:
                    flags.add('check_unmatched')
                    proposals.append([name,d['label'],d['score'],round(best,4),*xy])
            frames.append([name,sha,r['camera'],'hold' if flags else 'unverified',
                           '|'.join(sorted(flags)),'',status])
    assert sum(r[5]=='add' for r in boxes)==sum(map(len,additions.values()))
    write(OUT/'tr1_frames.csv','file sha256 camera state reasons duplicate_of detector',frames)
    write(OUT/'tr1_boxes.csv','file line original draft_class tag action x1 y1 x2 y2',boxes)
    write(OUT/'tr1_unmatched.csv','file model_label score max_iou x1 y1 x2 y2',proposals)
    return dict(frames=Counter(r[3] for r in frames), excluded=Counter(r[4] for r in frames if r[3]=='exclude'),
                detector=Counter(r[-1] for r in frames), draft_boxes=len(boxes),
                changes=sum(r[5]=='change' for r in boxes), additions=sum(r[5]=='add' for r in boxes),
                unmatched=len(proposals),
                unmatched_frames=len({r[0] for r in proposals}))


def mio():
    rows = list(read(REPORTS/'mio/images.csv'))
    counts = Counter(r['sha256'] for r in rows)
    labels = defaultdict(list)
    with (REPORTS/'mio/gt_train.csv').open() as f:
        for line,(key,label,*coords) in enumerate(csv.reader(f),1):
            labels[key].append((line,label,tuple(map(int,coords))))
    subtypes = {(r['image_id'],tuple(int(r[k]) for k in COORDS)):r['subtype']
                for r in read(BASE/'config/ml/van-subtypes.csv')}
    frames, boxes = [], []
    for r in rows:
        if r['split']!='train':
            continue
        key, sha = r['id'],r['sha256']
        if counts[sha]>1:
            frames.append([key,sha,'exclude','repeated_hash'])
            continue
        flags = set()
        items = labels[key]
        if not items:
            flags.add('empty')
        for line,label,xy in items:
            x1,y1,x2,y2 = xy
            if not (0<=x1<x2<int(r['width']) and 0<=y1<y2<int(r['height'])):
                flags.add('geometry')
            if label in ('motorized_vehicle','articulated_truck'):
                flags.add(label)
        if 'geometry' in flags or 'empty' in flags:
            frames.append([key,sha,'exclude','|'.join(sorted(flags))])
            continue
        for line,label,xy in items:
            target = TARGET.get(label,'')
            action = 'mapped' if target else 'check_non_target'
            if label in ('motorized_vehicle','articulated_truck'):
                action = 'review'
            tag = subtypes.get((key,xy),'unknown') if target=='Van' else ''
            boxes.append([key,line,label,target,tag,action,*xy])
        frames.append([key,sha,'hold' if flags else 'unverified','|'.join(sorted(flags))])
    write(OUT/'mio_frames.csv','id sha256 state reasons',frames)
    write(OUT/'mio_boxes.csv','id line original draft_class tag action x1 y1 x2 y2',boxes)
    return dict(frames=Counter(r[2] for r in frames),draft_boxes=len(boxes))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    summary = dict(TR1=tr1(),MIO=mio())
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)

