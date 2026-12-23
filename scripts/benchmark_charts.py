"""Make numbered contact sheets for manual review of unmatched detections."""
from pathlib import Path
import json
import csv
from functools import lru_cache
from PIL import Image
from prepare_review import BASE, TR, read

OUT = TR/'benchmark'
models = ['SSDLite','YOLO11n','YOLO11s']
runs = [json.loads((OUT/f'{m}.json').read_text()) for m in models]
samples = list(read(TR/'quality/sample.csv'))
flags = []
for i, row in enumerate(samples):
    for j,run in enumerate(runs):
        assert run[i]['file']==row['file']
        for p in run[i]['predictions']:
            if p['flag']:
                flags.append((len(flags)+1,i,j,p))


@lru_cache(2)
def frame(i):
    return Image.open(BASE/'data/raw/TR1/train/images'/samples[i]['file']).convert('RGB')


def chart():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    source = list(read(TR/'quality/boxes.csv'))
    for start in range(0,len(flags),42):
        fig,axes=plt.subplots(7,6,figsize=(13.2,10.5),dpi=100)
        for ax in axes.flat:
            ax.axis('off')
        for ax,(key,i,j,p) in zip(axes.flat,flags[start:start+42]):
            im=frame(i)
            a,b,c,d=[v*size for v,size in zip(p['box'],im.size*2)]
            rw,rh=max(18,(c-a)*.65),max(16,(d-b)*.58)
            x,y=int(max(0,a-rw)),int(max(0,b-rh))
            ax.imshow(im.crop((x,y,int(min(im.width,c+rw)),int(min(im.height,d+rh)))))
            ax.set_autoscale_on(False)
            for r in source:
                if int(r['frame'])==i+1:
                    l,t,u,v=[int(r[k]) for k in ['x1','y1','x2','y2']]
                    ax.add_patch(Rectangle((l-x,t-y),u-l,v-t,fill=False,edgecolor='cyan',lw=.9))
            ax.add_patch(Rectangle((a-x,b-y),c-a,d-b,fill=False,edgecolor='yellow',lw=1))
            ax.set_title(f"{key} F{i+1} {'Dns'[j]} {p['label']} {p['iou']:.2f}",fontsize=9,pad=1)
        fig.subplots_adjust(left=.005,right=.995,top=.98,bottom=.005,wspace=.03,hspace=.18)
        fig.savefig(OUT/f'flags{start}.jpg')
        plt.close(fig)


if __name__=='__main__':
    chart()
