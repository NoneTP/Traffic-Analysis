"""Summarize frozen spot checks. Refuse to apply reviews to changed predictions."""
import json
from collections import Counter
from statistics import mean,median
from benchmark_charts import OUT, models, runs, samples, flags
from prepare_review import BASE, TR, read, write


def report():
    review=list(read(BASE/'config/ml/tr1-benchmark-review.csv'))
    assert len(review)==len(flags)
    for r,(key,i,j,p) in zip(review,flags):
        assert (int(r['id']),r['file'],r['model'],r['label'])==(key,samples[i]['file'],models[j],p['label'])
        assert all(abs(float(r[k])-v)<1e-5 for k,v in zip(('x1','y1','x2','y2'),p['box']))
        p.update(finding=r['finding'],id=key)
    rows=[]
    stats=[]
    for model,run in zip(models,runs):
        times=[r['ms'] for r in run]
        counts=Counter()
        for sample,r in zip(samples,run):
            det=r['predictions']
            found=[p['finding'] for p in det if p['flag']]
            counts.update(found)
            signal=sample['omission_signal']
            if found:
                counts[signal]+=1
            if 'visible_vehicle' in found:
                counts['visible_frames']+=1
                if signal=='clear':
                    counts['visible_clear']+=1
            rows.append([sample['frame'],r['file'],model,signal,len(det),len(found),
                         found.count('visible_vehicle'),round(r['ms'],2)])
        stats.append([model,sum(counts[k] for k in ('clear','possible','none')),counts['clear'],
                      counts['visible_clear'],counts['visible_frames'],sum(p['flag'] for r in run for p in r['predictions']),
                      counts['visible_vehicle'],counts['uncertain'],counts['duplicate_cab']+counts['already_boxed_trailer'],
                      round(mean(times),2),round(median(times),2),round(1000/mean(times),2)])
    header='model flagged_frames flagged_clear visible_clear visible_frames proposals visible uncertain redundant mean_ms median_ms fps'
    write(OUT/'summary.csv',header,stats)
    write(OUT/'frames.csv','frame file model signal detections proposals visible ms',rows)
    records=[]
    for i,s in enumerate(samples):
        boxes=[dict(label=r['label'],xy=[int(r[k]) for k in ('x1','y1','x2','y2')]) for r in read(TR/'quality/boxes.csv')
               if r['file']==s['file']]
        assert len(boxes)==int(s["box_count"])
        records.append(dict(file=s['file'],signal=s['omission_signal'],example=s['example'],boxes=boxes,
                            predictions=[run[i]['predictions'] for run in runs]))
    template=(BASE/'scripts/benchmark_tr1.html').read_text(encoding='utf8')
    (OUT/'index.html').write_text(template.replace('/*DATA*/',json.dumps([stats,records]).replace('<',r'\u003c')),encoding='utf8')


if __name__=='__main__':
    report()
