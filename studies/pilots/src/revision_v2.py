"""Prospective follow-up after v1 failures, fresh RNG streams. Not a new theorem."""
from datetime import datetime,timezone
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier,ExtraTreesRegressor
from synthetic_suite import judge_data,boxes,box_metrics
from common import *

def register():
    p=ROOT/'protocol'/'revision_v2.json'
    if not p.exists():
        p.write_text(__import__('json').dumps({'registered_utc':datetime.now(timezone.utc).isoformat(),'trigger':'v1 overconservative two-bound sum; constrained repair loses to equal-information direct correction','new_rng_offset':90000,'fixed_design':['Single binary union loss max(true_error,proxy_error), calibrated on fresh gold audit examples','Geometry architecture selected on independent 1000-sample development set only; fresh test for confirmation','Retain original runs; do not tune on v2 test outcomes'],'novelty_warning':'Union-event identity and model selection are standard, not original theorems'},indent=2))

def judge_v2():
    rows=[];certs=[]
    for seed in SEEDS:
        s=seed+90000;x,y,z=judge_data(8000,s);opts=dict(max_iter=100,max_depth=3,l2_regularization=3,random_state=seed)
        proxy=HistGradientBoostingClassifier(**opts).fit(x,z);gold=HistGradientBoostingClassifier(**opts).fit(x,y)
        xc,yc,zc=judge_data(2500,s+1000);pc=proxy.predict_proba(xc)[:,1];gc=gold.predict_proba(xc)[:,1]
        union=np.maximum(yc,zc);assert np.array_equal(union,zc+((yc==1)&(zc==0)))
        schemes=[('proxy_only',pc,zc,None),('gold_direct',gc,yc,None),('two_bound_sum',gc,zc,((yc==1)&(zc==0)).astype(int)),('joint_error_envelope',gc,union,None)]
        for name,sc,loss,extra in schemes:
            cert,grid=certify(sc,loss,extra_loss=extra);certs.append({'seed':seed,'method':name,'certificate':cert,'grid':grid})
            for shift in [False,True]:
                xt,yt,zt=judge_data(5000,s+3000,shift);p=(proxy if name=='proxy_only' else gold).predict_proba(xt)[:,1];m=p<=cert['threshold'] if cert else np.zeros(len(p),bool)
                rows.append({'seed':seed,'method':name,'distribution':'shift' if shift else 'iid','coverage':float(m.mean()),'true_error':float(yt[m].mean()) if m.any() else None,'judge_error':float(zt[m].mean()) if m.any() else None,'calibrated_bound':cert['upper_bound'] if cert else None,'risk_claim_valid_distribution':not shift})
    save('E4v2_raw.json',rows);save('E4v2_certificates.json',certs);save('E4v2_summary.json',summarize(rows,['distribution','method'],['coverage','true_error','judge_error','calibrated_bound']))

def geometry_v2():
    rows=[];selection=[]
    for seed in SEEDS:
        s=seed+90000;gt,b,c,conf,x,u=boxes(3000,s);opts=dict(n_estimators=64,min_samples_leaf=8,max_depth=12,n_jobs=2,random_state=seed)
        direct=ExtraTreesRegressor(**opts).fit(x,gt-b);recover=ExtraTreesRegressor(**opts).fit(x,gt-u)
        def variants(bb,xx,uu):
            pp=uu+recover.predict(xx);cc=np.c_[np.clip(pp[:,:2],uu[:,:2],bb[:,:2]),np.clip(pp[:,2:],bb[:,2:],uu[:,2:])]
            return {'direct_residual':bb+direct.predict(xx),'constrained_recover_correct':cc}
        gd,bd,_,_,xd,ud=boxes(1000,s+6000);dv=variants(bd,xd,ud);scores={k:box_metrics(gd,v)['iou'] for k,v in dv.items()};chosen=max(scores,key=scores.get);selection.append({'seed':seed,'development_iou':scores,'selected':chosen})
        for shift in [False,True]:
            gg,bb,_,_,xx,uu=boxes(1800,s+10000+3000*shift,shift)
            vs=variants(bb,xx,uu);vs['development_selected']=vs[chosen].copy()
            for name,p in vs.items():rows.append({'seed':seed,'distribution':'shift' if shift else 'iid','method':name,**box_metrics(gg,p)})
    save('E2v2_raw.json',rows);save('E2v2_selection.json',selection);save('E2v2_summary.json',summarize(rows,['distribution','method'],['iou','region_recall','complete_box_coverage']))

if __name__=='__main__':
    register();judge_v2();geometry_v2();print('Fresh-data revision v2 completed')
