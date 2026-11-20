"""Synthetic mechanism tests. These do NOT reproduce published experiments.
No test labels/boxes are input to fitted models or threshold selection.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import time,numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingClassifier
from common import *
def evidence(n,seed,repeats):
    g=np.random.default_rng(seed);truth=g.integers(0,2,n);ng=g.integers(1,6,n);mask=np.arange(5)[None,:]<ng[:,None]
    r=g.uniform(.58,.9,(n,5));support=np.where(g.random((n,5))<r,truth[:,None],1-truth[:,None]);reported=expit(logit(r)+.7)
    copies=np.full((n,5),repeats) if isinstance(repeats,int) else g.integers(*repeats,(n,5))
    weights=logit(reported)*(2*support-1)*mask
    ps={'naive_noisy_or':1-np.prod(np.where(mask&(support==1),(1-reported)**copies,1.),axis=1),'independent_log_odds':expit((weights*copies).sum(1)),'deduplicated_log_odds':expit(weights.sum(1))}
    feats=np.c_[weights.sum(1),ng,(support*mask).sum(1),(reported*mask).sum(1)/ng]
    return truth,ps,feats

def run_evidence():
    rows=[];inv=[]
    for seed in SEEDS:
        y,ps,x=evidence(5000,seed,(1,4));model=LogisticRegression(C=1,max_iter=300).fit(x,y)
        for k in [1,3,12]:
            y,ps,x=evidence(4000,seed+1000,k);ps['dedup_plus_calibration']=model.predict_proba(x)[:,1]
            for name,p in ps.items():rows.append({'seed':seed,'duplicates':k,'method':name,**binary_metrics(y,p)})
        _,_,xa=evidence(1000,seed+2000,1);_,_,xb=evidence(1000,seed+2000,20);diff=np.max(abs(model.predict_proba(xa)-model.predict_proba(xb)))
        inv.append({'seed':seed,'max_duplicate_only_prediction_change':float(diff)});assert diff==0
    save('E1_evidence_raw.json',rows);save('E1_invariance.json',inv);save('E1_evidence_summary.json',summarize(rows,['duplicates','method'],['brier','ece','accuracy','confidence90_coverage','confidence90_error']))

def geom_features(b,c,conf):
    lo=np.minimum(b[:,:2],c[:,:,:2].min(1));hi=np.maximum(b[:,2:],c[:,:,2:].max(1));u=np.c_[lo,hi]
    f=np.c_[b,b[:,2:]-b[:,:2],b.mean(1),u,u-b,c.mean(1),c.std(1),conf.mean(1),conf.min(1),conf.max(1)]
    return f,u

def boxes(n,seed,shift=False):
    r=np.random.default_rng(seed);wh=r.uniform(.08,.35,(n,2));xy=r.uniform(.03,.6,(n,2));gt=np.c_[xy,xy+wh]
    shrink=r.uniform(.03,.20,(n,4));sign=np.array([1,1,-1,-1]);scale=np.tile(wh,(1,2));noise=r.normal(0,.025 if not shift else .085,(n,4));b=gt+scale*(sign*shrink+noise)
    cand=[];scores=[]
    for j in range(5):
        bias=r.uniform(-.18,.22,(n,4))*sign+r.normal(0,.08,(n,4));outlier=r.random(n)<(.04 if not shift else .28);bias[outlier]+=r.normal(0,.7,(outlier.sum(),4))
        c=gt+scale*bias;c[:,2:]=np.maximum(c[:,2:],c[:,:2]+.01);conf=np.clip(.85-.8*np.abs(bias).mean(1)+r.normal(0,.08,n),.1,.99);cand.append(c);scores.append(conf)
    c=np.stack(cand,1);conf=np.stack(scores,1);f,u=geom_features(b,c,conf);return gt,b,c,conf,f,u

def box_metrics(gt,b):
    b=np.clip(b,0,1);b[:,2:]=np.maximum(b[:,2:],b[:,:2]+1e-5);inter=np.prod(np.maximum(0,np.minimum(gt[:,2:],b[:,2:])-np.maximum(gt[:,:2],b[:,:2])),axis=1);ag=np.prod(gt[:,2:]-gt[:,:2],axis=1);ab=np.prod(b[:,2:]-b[:,:2],axis=1)
    prec=inter/ab;rec=inter/ag;iou=inter/(ab+ag-inter);covered=(b[:,:2]<=gt[:,:2]+1e-9).all(1)&(b[:,2:]>=gt[:,2:]-1e-9).all(1)
    return {'iou':float(iou.mean()),'region_recall':float(rec.mean()),'region_precision':float(prec.mean()),'region_f1':float((2*prec*rec/(prec+rec+1e-12)).mean()),'complete_box_coverage':float(covered.mean()),'area_ratio':float(np.mean(ab/ag))}

def run_boxes():
    rows=[]
    for seed in SEEDS:
        gt,b,c,conf,x,u=boxes(3000,seed);opts=dict(n_estimators=64,min_samples_leaf=8,max_depth=12,n_jobs=2,random_state=seed)
        direct=ExtraTreesRegressor(**opts).fit(x,gt-b);residual=ExtraTreesRegressor(**opts).fit(x,gt-u)
        def corrected(b,u,x):
            p=u+residual.predict(x);return np.c_[np.clip(p[:,:2],u[:,:2],b[:,:2]),np.clip(p[:,2:],b[:,2:],u[:,2:])]
        gcal,bcal,_,_,xc,uc=boxes(800,seed+5000);pc=corrected(bcal,uc,xc);errors=np.max(np.c_[pc[:,:2]-gcal[:,:2],gcal[:,2:]-pc[:,2:]],axis=1);k=min(len(errors),int(np.ceil((len(errors)+1)*.95)));q=max(0.,np.sort(errors)[k-1])
        for shift in [False,True]:
            gt,b,c,conf,x,u=boxes(1800,seed+10000+int(shift)*3000,shift);avg=(c*conf[:,:,None]).sum(1)/conf.sum(1)[:,None];p=corrected(b,u,x)
            variants={'baseline':b,'confidence_weighted_boxes':avg,'inflation_only':u,'direct_residual_same_information':b+direct.predict(x),'recover_then_correct':p,'recover_correct_conformal':p+np.array([-q,-q,q,q])}
            for name,pred in variants.items():rows.append({'seed':seed,'distribution':'shift' if shift else 'iid','method':name,**box_metrics(gt,pred)})
    save('E2_boxes_raw.json',rows);save('E2_boxes_summary.json',summarize(rows,['distribution','method'],['iou','region_recall','region_precision','region_f1','complete_box_coverage','area_ratio']))

def progress(n,seed,stall):
    r=np.random.default_rng(seed);length=r.integers(2,20,n);state=r.uniform(.03,.15,n);contr=np.zeros(n);history=np.zeros(n)
    for t in range(20):
        active=t<length;repeat=r.random(n)<stall;conflict=(r.random(n)<.08)&active;delta=r.uniform(.025,.12,n)*active*(~repeat);state=np.clip(state+delta-.13*conflict,0,1);contr=np.maximum(contr*.8,conflict*.7);history+=active*repeat
    reliability=r.uniform(.7,1,n);prob=expit(7*(state-.6)-2*contr+.7*(reliability-.8));y=r.binomial(1,prob);obs=np.c_[np.clip(state+r.normal(0,.06,n),0,1),np.clip(contr+r.normal(0,.05,n),0,1),reliability,history/length];return y,length[:,None],obs

def run_progress():
    rows=[]
    for seed in SEEDS:
        y,t,s=progress(6000,seed,.15);models={}
        for name,x in [('step_count',t),('observable_state',s),('state_plus_count',np.c_[s,t])]:models[name]=HistGradientBoostingClassifier(max_iter=90,max_depth=3,l2_regularization=1,random_state=seed).fit(x,y)
        for shift,stall in [('iid',.15),('duplicate_stall_shift',.65)]:
            y,t,s=progress(4000,seed+2000,stall)
            for name,x in [('step_count',t),('observable_state',s),('state_plus_count',np.c_[s,t])]:rows.append({'seed':seed,'distribution':shift,'method':name,**binary_metrics(y,models[name].predict_proba(x)[:,1])})
    save('E3_progress_raw.json',rows);save('E3_progress_summary.json',summarize(rows,['distribution','method'],['brier','ece','accuracy']))

def judge_data(n,seed,shift=False):
    r=np.random.default_rng(seed);difficulty=r.uniform(0,1,n);copies=r.integers(1,5 if not shift else 14,n);lowbit=r.integers(0,2,n);action=r.integers(0,3,n);domain=r.integers(0,3,n)
    truth_p=expit(-3.8+3.7*difficulty+.14*copies+.5*lowbit-.35*action+.25*domain);truth=r.binomial(1,truth_p);sensitivity=expit(1.2-.5*lowbit-.17*copies-.25*action);proxy=truth*r.binomial(1,sensitivity)+(1-truth)*r.binomial(1,.01,n);x=np.c_[difficulty,copies,lowbit,action,domain];return x,truth,proxy

def run_judge():
    rows=[];certs=[]
    for seed in SEEDS:
        x,y,z=judge_data(8000,seed);opts=dict(max_iter=100,max_depth=3,l2_regularization=3,random_state=seed)
        proxy=HistGradientBoostingClassifier(**opts).fit(x,z);gold=HistGradientBoostingClassifier(**opts).fit(x,y);xc,yc,zc=judge_data(2500,seed+1000);pc=proxy.predict_proba(xc)[:,1];gc=gold.predict_proba(xc)[:,1]
        schemes=[('proxy_only_certificate',pc,zc,None),('gold_direct_certificate',gc,yc,None),('proxy_plus_missed_failure_bound',gc,zc,((yc==1)&(zc==0)).astype(int))]
        for name,sc,loss,extra in schemes:
            cert,detail=certify(sc,loss,extra_loss=extra);certs.append({'seed':seed,'method':name,'certificate':cert,'grid':detail})
            for shift in [False,True]:
                xx,yy,zz=judge_data(5000,seed+3000,shift);p=(proxy if name.startswith('proxy_only') else gold).predict_proba(xx)[:,1];accept=p<=cert['threshold'] if cert else np.zeros(len(p),bool)
                rows.append({'seed':seed,'method':name,'distribution':'shift' if shift else 'iid','coverage':float(accept.mean()),'true_error':float(yy[accept].mean()) if accept.any() else None,'judge_error':float(zz[accept].mean()) if accept.any() else None,'calibrated_bound':cert['upper_bound'] if cert else None,'test_target_exceeded':bool(accept.any() and yy[accept].mean()>.1)})
    save('E4_judge_raw.json',rows);save('E4_certificates.json',certs);save('E4_judge_summary.json',summarize(rows,['distribution','method'],['coverage','true_error','judge_error','calibrated_bound']))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--part',choices=['all','evidence','boxes','progress','judge'],default='all');args=p.parse_args()
    for name,fn in [('evidence',run_evidence),('boxes',run_boxes),('progress',run_progress),('judge',run_judge)]:
        if args.part in ['all',name]:
            start=time.time();fn();print(name,'done',round(time.time()-start,2),'sec',flush=True)
