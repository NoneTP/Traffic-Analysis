"""Offline TR1 review. Raw images stay in place and all proposed boxes remain separate."""
from collections import defaultdict
import json
from pathlib import Path
from prepare_review import BASE, OUT, read


def build():
    grouped = defaultdict(lambda: dict(boxes=[], candidates=[], notes=[]))
    for r in read(OUT/'tr1_frames.csv'):
        if r['state']!='exclude':
            grouped[r['file']].update(state=r['state'], reasons=r['reasons'], detector=r['detector'])
    for source, key, label in [('tr1_boxes','boxes','draft_class'),('tr1_unmatched','candidates','model_label')]:
        for r in read(OUT/(source+'.csv')):
            text = r[label] or '?'
            if key=='boxes':
                text += ' '+r['action']+' '+r['original']+' '+r['line']
            else:
                text += ' '+r['score']
            grouped[r['file']][key].append([text]+[float(r[k]) for k in ('x1','y1','x2','y2')])
    for r in read(BASE/'config/ml/tr1-four-frame-review.csv'):
        if r['action']=='missing':
            grouped[r['file']]['notes'].append([r['proposal']]+[int(r[k]) for k in ('x1','y1','x2','y2')])
    order = sorted(grouped,key=lambda f: ('additional_review' not in grouped[f]['reasons'],
                   'full_review_hold' not in grouped[f]['reasons'],not grouped[f]['candidates'],
                   f.split('.')[0].isdigit(),f))
    template = Path(__file__).with_name('tr1_drafts.html').read_text(encoding='utf8')
    payload = json.dumps({name:grouped[name] for name in order}).replace('<',r'\u003c')
    (OUT/'index.html').write_text(template.replace('/*RECORDS*/',payload),encoding='utf8')


if __name__=='__main__':
    build()

