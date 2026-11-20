"""Metrics for actual local pilot experiments; not claimed as application benchmarks."""
from pathlib import Path
import json,numpy as np
from scipy.stats import beta
ROOT=Path(__file__).resolve().parents[1];SEEDS=[11,23,37,51,71]
def save(name,obj):(ROOT/'results'/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))
def ece(y,p):
    total=0.
    for i in range(10):
        m=(p>=i/10)&((p<(i+1)/10) if i<9 else (p<=1))
        if m.any():total+=m.mean()*abs(p[m].mean()-y[m].mean())
    return float(total)
def binary_metrics(y,p):
    p=np.clip(p,1e-7,1-1e-7);sel=(p>.9)|(p<.1)
    return {'brier':float(np.mean((p-y)**2)),'logloss':float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),'ece':ece(y,p),'accuracy':float(np.mean((p>=.5)==y)), 'confidence90_coverage':float(sel.mean()),'confidence90_error':float(np.mean((p[sel]>=.5)!=y[sel])) if sel.any() else None}
def cp_upper(k,n,delta):
    return 1. if n==0 or k==n else float(beta.ppf(1-delta,k+1,n-k))
def certify(scores,loss,alpha=.1,delta=.05,grid=None,extra_loss=None):
    grid=np.linspace(0,1,21) if grid is None else np.asarray(grid);K=len(grid);best=None;records=[]
    for th in grid:
        m=scores<=th;n=int(m.sum());k=int(loss[m].sum());ub=cp_upper(k,n,delta/(K*(2 if extra_loss is not None else 1)))
        if extra_loss is not None:ub=min(1.,ub+cp_upper(int(extra_loss[m].sum()),n,delta/(2*K)))
        rec={'threshold':float(th),'accepted':n,'errors':k,'upper_bound':ub,'valid':bool(n>0 and ub<=alpha)};records.append(rec)
        if rec['valid'] and (best is None or n>best['accepted']):best=rec
    return best,records
def summarize(rows,groups,metrics):
    from collections import defaultdict
    buf=defaultdict(list)
    for r in rows:buf[tuple(r[k] for k in groups)].append(r)
    result=[]
    for key,rs in buf.items():
        o=dict(zip(groups,key));o['runs']=len(rs)
        for m in metrics:
            a=np.array([r[m] for r in rs if r.get(m) is not None],float)
            o[m+'_mean']=float(a.mean()) if len(a) else None;o[m+'_sd']=float(a.std(ddof=1)) if len(a)>1 else 0. if len(a) else None
        result.append(o)
    return result
