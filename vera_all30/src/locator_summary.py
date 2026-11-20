"""Paired summaries for fully observed locator cells while official neural inference continues."""
import csv,json,gzip,collections
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];res=root/'results'
def main():
    data=collections.defaultdict(dict)
    for line in gzip.open(res/'locator_fields_in_progress.jsonl.gz','rt'):
        r=json.loads(line);data[r['arm'],r['split']][r['id']]=r
        if r['split'] in ('original','additional'):data[r['arm'],'FUNSD522'][r['id']]=r
    sizes={'original':93,'additional':429,'gate':60,'select':58,'FUNSD522':522,'external':287};out=[]
    for (arm,s),docs in sorted(data.items()):
        if len(docs)!=sizes[s]:continue
        for comp in dict.fromkeys(['02',{'13':'11','15':'14','18':'17','19':'18','20':'18','08':'07','10':'08'}.get(arm,'02')]):
            base=data[comp,s]
            if len(base)!=len(docs):continue
            delta=[];pages=[]
            for i,x in sorted(docs.items()):delta.append(x['exact']-base[i]['exact']);pages.append(x['page'])
            _,idx=np.unique(pages,return_inverse=True);sums=np.bincount(idx,weights=delta);den=np.bincount(idx);rng=np.random.default_rng(40631);ii=rng.integers(0,len(den),(4000,len(den)))
            low,high=np.quantile(sums[ii].sum(1)/den[ii].sum(1),[.025,.975])
            out.append(dict(arm=arm,split=s,n=len(docs),documents=len(den),correct=sum(x['exact'] for x in docs.values()),baseline=comp,baseline_correct=sum(x['exact'] for x in base.values()),fixed=delta.count(1),lost=delta.count(-1),delta_pp=100*np.mean(delta),low_pp=100*low,high_pp=100*high))
    with (res/'locator_comparisons_verified.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print(len(out),'complete comparisons')
if __name__=='__main__':main()
