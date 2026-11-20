"""Score only completed reader evaluations at the exact same fixed-right crop."""
from pathlib import Path
import csv,json,gzip,collections,sqlite3
import numpy as np
root=Path(__file__).resolve().parents[1];res=root/'results';cache=root/'cache'
def norm(s):return ' '.join(s.lower().split())
def main():
    qs=[q for name in ('funsd','external') for q in json.loads((res/(name+'_manifest.json')).read_text()) if q['split']!='fit']
    menus=json.load(gzip.open(cache/'menu_base.json.gz'));cn=sqlite3.connect(cache/'reads.sqlite')
    raw={(p,k,m):(s,c,tm) for p,k,m,s,c,tm in cn.execute('select * from reads')};cn.close();out=[];detail=[]
    for method in ('trocr','ctc'):
        for sp in ('gate','select','original','additional','FUNSD522','external'):
            xx=[q for q in qs if q['split']==sp or sp=='FUNSD522' and q['split'] in ('original','additional')]
            sr=[];pg=[];recs=[]
            for q in xx:
                a=menus[q['id']]['02'];key=(q['page'],','.join(map(str,a['rect'])))
                if (*key,method) not in raw:break
                one=raw[*key,method];base=raw[*key,'psm7'];v=int(norm(one[0])==norm(q['answer']));b=int(norm(base[0])==norm(q['answer']));sr.append((v,b));pg.append(q['page'])
                if sp!='FUNSD522':recs.append(dict(id=q['id'],page=q['page'],split=q['split'],reader=method,raw=one[0],confidence=one[1],seconds=one[2],psm7=base[0],truth=q['answer'],box=a['rect'],oracle_box=q['truth'],em=v,psm7_em=b))
            if len(sr)!=len(xx):continue
            detail+=recs;sr=np.asarray(sr);delta=sr[:,0]-sr[:,1];pages,idx=np.unique(pg,return_inverse=True)
            cnt=np.bincount(idx);su=np.bincount(idx,weights=delta);rng=np.random.default_rng(40631);ix=rng.integers(0,len(cnt),(4000,len(cnt)));lo,hi=np.quantile(su[ix].sum(1)/cnt[ix].sum(1),[.025,.975])
            out.append(dict(reader=method,split=sp,n=len(xx),em=int(sr[:,0].sum()),psm7_em=int(sr[:,1].sum()),fix=int((delta==1).sum()),loss=int((delta==-1).sum()),delta_pp=100*delta.mean(),low_pp=100*lo,high_pp=100*hi))
    with (res/'fixed_crop_neural_crosscheck.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    with gzip.open(res/'fixed_crop_neural_crosscheck.jsonl.gz','wt') as f:
        for v in detail:f.write(json.dumps(v)+'\n')
    print([r for r in out if r['split'] in ('FUNSD522','external')])
if __name__=='__main__':main()
