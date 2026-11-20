"""Paid OCR-purchase and reread trade-off on frozen real predictions. Costs are assumed units."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from doc_score import interval,qfeatures
from doc_inputs import ROOT,key
def main():
    records=[json.loads(l) for l in (ROOT/'data'/'inputs.jsonl').open()];rr=ROOT/'results';sc=pd.read_csv(rr/'doc_scored.csv');sc=sc[sc.arm.isin(['V','VO'])];v=sc[sc.arm=='V'].set_index('id');alt=sc[sc.arm=='VO'].set_index('id')
    gens={(r['arm'],r['id']):r for r in map(json.loads,(rr/'doc_generations.jsonl').read_text().splitlines())};idx=[r['id'] for r in records];v=v.loc[idx];alt=alt.loc[idx]
    feat=np.array([qfeatures(r,gens['V',r['id']]) for r in records]);grp=v.group.to_numpy();err=alt.em.to_numpy()-v.em.to_numpy()
    tr=np.flatnonzero(v.split=='fit');dev=np.flatnonzero(v.split=='dev');test=np.flatnonzero(v.split=='test')
    supp=v[['ocr_match','ocr_fraction']].to_numpy();screened=np.c_[feat,supp];cheap=feat[:,0];exact=supp[:,0].astype(int);h=np.array([key('screened-doc'+s)/2**64 for s in idx]);tie=np.array([key('screen-order'+s)/2**64 for s in idx]);hi=cheap>np.median(cheap[tr])
    def reg(x):return ExtraTreesRegressor(n_estimators=80,min_samples_leaf=15,max_depth=6,random_state=121,n_jobs=1).fit(x[tr],err[tr]).predict(x)
    p0,p1=reg(feat),reg(screened);s0=np.zeros(len(idx));s1=s0.copy()
    for bit in [0,1]:
        m=hi==bit;s0[m]=err[tr][m[tr]].mean()
        for e in [0,1]:
            g=m&(exact==e);s1[g]=(err[tr][g[tr]].sum()+8*s0[m][0])/(g[tr].sum()+8)
    rec=[]; primary=[]
    for budget in [.25,.5,.75]:
        for cost in [.05,.10,.20]:
            store={}
            for portion in [0,.25,.5,.75,5/6,1.]:
                for family in ['simple_bins','action_value']:
                    for split,jj in [('dev',dev),('test',test)]:
                        n=len(jj);nck=round(portion*n);mk=np.zeros(n,bool);mk[np.argsort(h[jj])[:nck]]=True
                        ranks=np.where(mk,s1[jj],s0[jj]) if family=='simple_bins' else np.where(mk,p1[jj],p0[jj])
                        k=int(np.floor(budget*n-cost*nck+1e-8));take=np.zeros(n,bool);take[np.lexsort((tie[jj],-ranks))[:k]]=True
                        ok=v.em.to_numpy()[jj]+take*err[jj];store[family,portion,split]=ok
                        rec.append(dict(budget=budget,screen_cost=cost,portion=portion,policy=family,split=split,n=n,checked=nck,upgraded=k,cost=(nck*cost+k)/n,correct=ok.sum(),em=ok.mean(),repair=((err[jj]>0)&take).sum(),harm=((err[jj]<0)&take).sum()))
            ts={}
            for family in ['simple_bins','action_value']:
                ts[family]=max([0,.25,.5,.75,5/6,1.],key=lambda t:store[family,t,'dev'].mean())
            cmp=store['action_value',ts['action_value'],'test']-store['simple_bins',ts['simple_bins'],'test'];lo,high=interval(cmp,grp[test])
            primary.append(dict(budget=budget,cost=cost,t_simple=ts['simple_bins'],t_learned=ts['action_value'],em_simple=store['simple_bins',ts['simple_bins'],'test'].mean(),em_learned=store['action_value',ts['action_value'],'test'].mean(),delta=cmp.mean(),lo=lo,hi=high,n=len(test)))
    pd.DataFrame(rec).to_csv(rr/'doc_paid_screen.csv',index=False);pd.DataFrame(primary).to_csv(rr/'doc_paid_screen_selected.csv',index=False)
if __name__=='__main__':main()
