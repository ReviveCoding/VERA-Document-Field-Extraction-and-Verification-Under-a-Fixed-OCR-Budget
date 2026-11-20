"""Independent reader-only cross-check before joint-policy fitting."""
from pathlib import Path
import csv,gzip,json,sqlite3,collections
import numpy as np
home=Path(__file__).resolve().parents[1];r=home/'results';c=home/'cache'
def normal(s):return ' '.join(s.lower().split())
def main():
    qs={q['id']:q for name in ('funsd','external') for q in json.loads((r/(name+'_manifest.json')).read_text()) if q['split']!='fit'}
    menu=json.load(gzip.open(c/'menu_base.json.gz','rt'));db=sqlite3.connect(c/'reads.sqlite')
    reads={(p,box,m):(raw,conf,tm) for p,box,m,raw,conf,tm in db.execute("select * from reads where reader in ('psm7','psm6')")};db.close()
    groups=collections.defaultdict(list);allrows=[]
    for i,q in qs.items():
        a=menu[i]['02'];key=q['page'],','.join(map(str,a['rect']));sv,sc,ss=reads[*key,'psm7'];tv,tc,ts=reads[*key,'psm6']
        base=sv if sc>=75 and sv else a['base'];be=int(normal(base)==normal(q['answer']))
        for k,pred,conf,tm in [('21',sv,sc,ss),('22',tv,tc,ts),('26',sv,sc,ss),('27',base,sc,ss)]:
            actual=int(normal(pred)==normal(q['answer']));row=dict(id=i,page=q['page'],split=q['split'],arm=k,prediction=pred,truth=q['answer'],truth_box=q['truth'],crop=a['rect'],confidence=conf,seconds=tm,em=actual,baseline_em=be)
            allrows.append(row);groups[k,q['split']].append(row)
            if q['split'] in ('original','additional'):groups[k,'FUNSD522'].append(row)
    out=[]
    for (k,s),items in sorted(groups.items()):
        d=np.asarray([x['em']-x['baseline_em'] for x in items]);pg,idx=np.unique([x['page'] for x in items],return_inverse=True)
        counts=np.bincount(idx);delta=np.bincount(idx,weights=d);rng=np.random.default_rng(40631);j=rng.integers(0,len(pg),(4000,len(pg)));low,high=np.quantile(delta[j].sum(1)/counts[j].sum(1),[.025,.975])
        out.append(dict(arm=k,split=s,n=len(items),correct=sum(i['em'] for i in items),baseline02=sum(i['baseline_em'] for i in items),fix=int((d==1).sum()),loss=int((d==-1).sum()),delta_pp=100*d.mean(),low_pp=100*low,high_pp=100*high))
    with (r/'tesseract_reader_crosscheck.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    with gzip.open(r/'tesseract_reader_crosscheck.jsonl.gz','wt') as f:
        for rec in allrows:f.write(json.dumps(rec)+'\n')
    print([(z['arm'],z['split'],z['correct']) for z in out if z['split'] in ['FUNSD522','external']])
if __name__=='__main__':main()
