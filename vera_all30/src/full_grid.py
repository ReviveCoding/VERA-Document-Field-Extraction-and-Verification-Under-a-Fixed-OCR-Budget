"""Complete the two-location by four-reader grid as an explicitly secondary comparison."""
import csv,gzip,json,sqlite3,time
from pathlib import Path
import numpy as np
import score_arms as sc
from common import RES,CACHE,plain,jread,stable
def main():
    original=list(sc.JOINT);sc.JOINT=original+[('15','trocr')]
    t=sc.Table(with_geo=False);extra=sqlite3.connect(CACHE/'extra_reads.sqlite')
    pool={(p,rc): (raw,co,sec) for p,rc,raw,co,sec in extra.execute("select page,rect,raw,conf,secs from reads where reader='trocr'")}
    physical=extra.execute('select count(*),sum(secs) from reads').fetchone();batchcount=extra.execute('select count(*) from batches').fetchone()[0]
    with gzip.open(RES/'full_grid_extra_reads.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow(['page','crop_px','reader','raw','confidence','batch_attributed_seconds']);w.writerows(extra.execute('select * from reads order by page,rect'))
    with gzip.open(RES/'full_grid_extra_batches.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow(['reader','first_crop','n','seconds']);w.writerows(extra.execute('select * from batches order by batch_id'))
    extra.close()
    for i in t.ids:
        if (i,'15','trocr') not in t.samples:
            key=(t.m[i]['page'],','.join(map(str,t.menus[i]['15']['rect'])));t.samples[i,'15','trocr']=pool[key]
    gate=t.groups['gate'];sel=t.groups['select'];opts=sc.JOINT
    fitpre=sc.fit([sc.pre(t,i,s) for i in gate for s in opts],[sc.em(t.raw(i,s)[0],t.m[i]) for i in gate for s in opts])
    xx=[];yy=[]
    for i in gate:
        for a in opts:
            n=sc.em(t.raw(i,a)[0],t.m[i]);old=sc.em(t.menus[i][a[0]]['base'],t.m[i])
            if n!=old:xx.append(sc.post(t,i,a));yy.append(n)
    fitpost=sc.fit(xx,yy);cases=[(i,s) for i in t.ids for s in opts]
    pre=dict(zip(cases,sc.prob(fitpre,[sc.pre(t,i,s) for i,s in cases])));post=dict(zip(cases,sc.prob(fitpost,[sc.post(t,i,s) for i,s in cases])))
    def choose(i,marg):return max(opts,key=lambda a:pre[i,a]+(marg if a==('02','psm7') else 0.))
    def run(i,marg,thr):
        a=choose(i,marg);accept=post[i,a]>=thr;return a,accept,t.read(i,a,accept)
    grid=[(m,h) for m in [.10,.05,.025,0.] for h in [.65,.75,.55,.50,.35,.25]]
    marg,thr=max(grid,key=lambda mh:sum(sc.em(run(i,*mh)[2],t.m[i]) for i in sel))
    primary={}
    primary_path=RES/'field_records.jsonl.gz'
    if not primary_path.exists():
        primary_path=RES/'field_records_before_geo.jsonl.gz'
    with gzip.open(primary_path,'rt') as stream:
        for x in map(json.loads,stream):
            if x['arm'] in ['02','29']:primary[x['id'],x['arm']]=x
    with gzip.open(RES/'full_grid_candidate_fields.csv.gz','wt',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['id','page','split','location','reader','crop_px','first','raw','confidence','seconds','raw_exact','first_exact'])
        for i in t.ids:
            q=t.m[i]
            for location,reader in opts:
                item=t.menus[i][location]
                raw,conf,secs=t.raw(i,(location,reader))
                writer.writerow([i,q['page'],q['split'],location,reader,','.join(map(str,item['rect'])),item['base'],raw,conf,secs,sc.em(raw,q),sc.em(item['base'],q)])
    rows=[];strata={}
    for i in t.ids:
        q=t.m[i];src,accept,pred=run(i,marg,thr);a=t.menus[i][src[0]];raw,conf,secs=t.raw(i,src);em=sc.em(pred,q)
        v=dict(id=i,page=q['page'],split=q['split'],truth=q['answer'],truth_boxes=q.get('truth_options',[q['truth']]),location=src[0],reader=src[1],crop=a['rect'],first=a['base'],raw=raw,confidence=conf,accepted=bool(accept),prediction=pred,em=em,anls=sc.pairscore(pred,q['answer'])[1],seconds=secs,physical_calls_when_served=1,baseline02=primary[i,'02']['em'],primary29=primary[i,'29']['em'],full_grid_oracle=int(any(sc.em(t.raw(i,s)[0],q) or sc.em(t.menus[i][s[0]]['base'],q) for s in opts)));rows.append(v)
        for sp in [q['split']]+(['FUNSD522'] if q['split'] in ('original','additional') else []):strata.setdefault(sp,[]).append(v)
    with gzip.open(RES/'joint_full_grid_records.jsonl.gz','wt') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    out=[]
    for sp,rs in strata.items():
        for b in ('baseline02','primary29'):
            delta=np.asarray([z['em']-z[b] for z in rs]);pages,idx=np.unique([z['page'] for z in rs],return_inverse=True);n=np.bincount(idx);su=np.bincount(idx,weights=delta);rng=np.random.default_rng(40631);ii=rng.integers(0,len(n),(4000,len(n)));lo,hi=np.quantile(su[ii].sum(1)/n[ii].sum(1),[.025,.975])
            out.append(dict(split=sp,baseline=b,n=len(rs),exact=sum(r['em'] for r in rs),baseline_exact=sum(r[b] for r in rs),fix=int((delta==1).sum()),loss=int((delta==-1).sum()),delta_pp=100*delta.mean(),low_pp=100*lo,high_pp=100*hi,chosen_added_action=sum((r['location'],r['reader'])==('15','trocr') for r in rs),oracle_any=sum(r['full_grid_oracle'] for r in rs)))
    with (RES/'joint_full_grid_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    import joblib
    joblib.dump((fitpre,fitpost),RES/'joint_full_grid_models.joblib')
    data=dict(margin=marg,threshold=thr,n=len(rows),unique_additional_inferences=physical[0],additional_batch_seconds=physical[1],additional_batches=batchcount,distinct_roles=['primary seven-action policy retained','exploratory fully crossed eight-action policy'],one_new_read_per_served_field=True)
    (RES/'joint_full_grid_done.json').write_text(json.dumps(data,indent=2));print(data)
if __name__=='__main__':main()
