"""Re-use all executed incumbent/oracle by PSM7/6 reads to isolate the localization-reader interaction."""
import csv,gzip,json,sqlite3,collections
from pathlib import Path
import numpy as np
home=Path(__file__).resolve().parents[1];res=home/'results';cache=home/'cache'
def norm(t):return ' '.join(t.lower().split())
def main():
    labels={v['id']:v for src in ('funsd','external') for v in json.loads((res/(src+'_manifest.json')).read_text()) if v['split']!='fit'}
    menu=json.load(gzip.open(cache/'menu_base.json.gz','rt'));cn=sqlite3.connect(cache/'reads.sqlite');physical={(p,b,r):(s,c) for p,b,r,s,c in cn.execute("select page,rect,reader,raw,conf from reads where reader like 'psm%'")};cn.close()
    cells=collections.defaultdict(dict);out=[];effects=[]
    for i,q in labels.items():
        for k in ('02','05'):
            a=menu[i][k]
            for rd in ('psm7','psm6'):
                raw,c=physical[q['page'],','.join(map(str,a['rect'])),rd]
                for name,ans in [('raw',raw),('guard75',raw if c>=75 and raw else a['base'])]:
                    e=int(norm(ans)==norm(q['answer']))
                    for sp in [q['split']]+(['FUNSD522'] if q['split'] in ('original','additional') else []):
                        cells[sp,k,rd,name][i]=e
    for ix,results in sorted(cells.items()):
        s,k,rd,ac=ix
        out.append(dict(split=s,loc=k,reader=rd,acceptance=ac,n=len(results),em=sum(results.values())))
    for s in ('original','additional','FUNSD522','external','gate','select'):
        for ac in ('raw','guard75'):
            ids=sorted(cells[s,'02','psm7',ac]);pg,index=np.unique([labels[i]['page'] for i in ids],return_inverse=True);cnt=np.bincount(index)
            delta=[]
            for i in ids:
                def e(k,rd):return cells[s,k,rd,ac][i]
                delta.append((e('05','psm6')-e('05','psm7'))-(e('02','psm6')-e('02','psm7')))
            x=np.bincount(index,weights=delta);rng=np.random.default_rng(40631);j=rng.integers(0,len(pg),(4000,len(pg)));lo,hi=np.quantile(x[j].sum(1)/cnt[j].sum(1),[.025,.975])
            effects.append(dict(split=s,acceptance=ac,n=len(ids),document_count=len(pg),difference_in_differences_pp=100*np.mean(delta),ci_low_pp=100*lo,ci_high_pp=100*hi))
    for n,t in [('loc_reader_cells',out),('loc_reader_effects',effects)]:
        with (res/(n+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(t[0]));w.writeheader();w.writerows(t)
    print([v for v in effects if v['split'] in ('FUNSD522','external')])
if __name__=='__main__':main()
