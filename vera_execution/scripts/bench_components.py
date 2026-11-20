"""Paired acquisition, frozen generator/verifier factorial and operations simulations."""
import csv, json, sys, warnings, copy, math
from pathlib import Path
import numpy as np
from scipy.stats import beta, binom
from sklearn.datasets import load_digits
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]; PILOT=ROOT/'pilot_rerun';sys.path.insert(0,str(PILOT/'src'))
from digits_suite import MLP, split_ids, corrupt, prob, risk_features
from common import SEEDS
torch.set_num_threads(2);warnings.filterwarnings('ignore',category=DeprecationWarning)
def export(name,rows):
    if not rows:raise ValueError(name)
    with (ROOT/'results'/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digits_factorial():
    d=load_digits();images=(d.data/16).astype('float32');y=d.target
    records=[]; cross=[]; action=[]; individual=[]
    for seed in SEEDS:
        weights=torch.load(PILOT/'models'/f'digits_{seed}.pt',weights_only=True);student=MLP([64,32,10]);student.load_state_dict(weights['student']);student.eval()
        teacher=MLP([64,128,64,10]);teacher.load_state_dict(weights['teacher']);teacher.eval()
        quant=torch.ao.quantization.quantize_dynamic(copy.deepcopy(teacher),{nn.Linear},dtype=torch.qint8)
        _,train,cal,test=split_ids(seed)
        def make(ids,offset,severity,prop):
            r=np.random.default_rng(seed*937+offset);n=len(ids)
            source=r.random(n)<prop
            front=corrupt(images[ids],seed+offset,severity)
            reread=corrupt(images[ids],seed+offset+1,.07)
            copyimg=corrupt(front,seed+offset+2,.25); alt=np.where(source[:,None],reread,copyimg)
            base=prob(student,front);second=prob(teacher,alt)
            flag=(r.random(n)<.75)==source;checked=(r.random(n)<.95)==source
            feat=risk_features(front,base)
            e0=base.argmax(1)!=y[ids];e1=second.argmax(1)!=y[ids]
            return feat,e0,e1,flag,checked,source,r.random(n),r.random(n),np.max(base,1)
        trainsets=[make(train,120+17*j,s,.5) for j,s in enumerate([.12,.24,.40,.55])]
        features=[]; gain=[];noflag=[]; g0=[]
        for f,a,b,s0,s1,_,_,_,_ in trainsets:
            diff=a.astype(int)-b.astype(int);noflag.append(f);g0.append(diff)
            for flag,v in [(s0,0),(s1,1)]:
                features.append(np.c_[f,flag,np.full(len(f),v)]);gain.append(diff)
        mk=lambda:ExtraTreesRegressor(n_estimators=60,min_samples_leaf=15,max_features=.85,random_state=seed,n_jobs=1)
        model=mk().fit(np.vstack(features),np.concatenate(gain));no=mk().fit(np.vstack(noflag),np.concatenate(g0))
        for j,(cond,s,prop) in enumerate([('mild',.12,.5),('iid',.24,.5),('occlusion',.50,.5),('low_original',.50,.15),('high_original',.50,.85)]):
            f,a,b,s0,s1,source,check_order,tie,confidence=make(test,450+31*j,s,prop);n=len(test)
            action.append(dict(seed=seed,condition=cond,n=n,base_correct=int((~a).sum()),reread_correct=int((~b).sum()),repair=int((a&~b).sum()),harm=int((~a&b).sum()),original_n=int(source.sum())))
            no_scores=no.predict(f)
            for t in [0,.25,.5,5/6,1.]:
                ck=np.zeros(n,bool);ck[np.argsort(check_order)[:round(t*n)]]=True
                fs=np.where(ck,s1,s0)
                score=model.predict(np.c_[f,fs,ck])
                for budget in [.25,.5,.75]:
                    slots=int(np.floor(budget*n-.1*ck.sum()+1e-8))
                    methods={'random':tie,'uncertainty':1-confidence,'flag':np.where(ck,np.where(fs,.95,.05),np.where(fs,.75,.25)),'learned_no_flag':no_scores,'learned':score,'oracle_source':source.astype(float),'oracle_gain':a.astype(int)-b.astype(int)}
                    for method,rank in methods.items():
                        chosen=np.zeros(n,bool); chosen[np.lexsort((tie,-np.asarray(rank)))[:slots]]=True
                        loss=np.where(chosen,b,a)
                        records.append(dict(seed=seed,condition=cond,policy=method,screen=t,budget=budget,n=n,checks=int(ck.sum()),upgrades=int(chosen.sum()),cost=(ck.sum()*.1+chosen.sum())/n,correct=int((~loss).sum()),accuracy=1-loss.mean(),repairs=int((a&~b&chosen).sum()),harms=int((~a&b&chosen).sum())))
                        if budget==.5 and t in [0,5/6] and method in ['flag','uncertainty','learned']:
                            for ix,err in zip(test,loss):individual.append(dict(seed=seed,condition=cond,screen=t,policy=method,image_id=int(ix),wrong=int(err)))
        with np.load(PILOT/'results'/f'E6_generated_arrays_{seed}.npz') as z:
            requested=z['requested_labels']; generated=[k for k in z.files if k!='requested_labels']
            for k in generated:
                x=z[k]
                pv=prob(teacher,x);qv=prob(quant,x)
                for nm,pp in [('FP32',pv),('INT8',qv)]:
                    ref=pv.argmax(1); pred=pp.argmax(1)
                    cross.append(dict(seed=seed,generator=k,verifier=nm,n=len(x),requested_class_matches=int((pred==requested).sum()),proxy_agreement=(pred==requested).mean(),changes_vs_FP32=int((pred!=ref).sum()),false_promotion_vs_FP32=int(((ref!=requested)&(pred==requested)).sum()),false_demotion_vs_FP32=int(((ref==requested)&(pred!=requested)).sum())))
    for name,rs in [('digit_policies',records),('digit_action_pairs',action),('digit_paired_selected',individual),('diffusion_factorial',cross)]:export(name,rs)
def capacity():
    rows=[]; analytic=[]; variant=[]; spend=[]
    for s in SEEDS:
        r=np.random.default_rng(9230+s);n=48000
        u=r.random((7,n)); orig=u[0]<.5;base=u[1]<.16;alt=u[2]<np.where(orig,.02,.18);basic=(u[3]<.75)==orig
        tie=u[6]
        for p in [.75,.90,.95,.99]:
            check=(u[4]<p)==orig
            for c in [0.,.05,.10,.20]:
                for t in [0,.25,.5,.75,5/6,1]:
                    ck=u[5]<t;flag=np.where(ck,check,basic)
                    q=np.where(ck,np.where(flag,p,1-p),np.where(flag,.75,.25))
                    slot=int(np.floor(.5*n-c*ck.sum()))
                    upgraded=np.zeros(n,bool);rank=np.lexsort((tie,-q));upgraded[rank[:slot]]=True
                    loss=np.where(upgraded,alt,base)
                    # Operating decisions use known model probabilities, not observed gold.
                    risk=np.where(upgraded,.18-.16*q,.16)
                    order=np.lexsort((tie,risk));pref=np.cumsum(risk[order])/np.arange(1,n+1)
                    good=np.flatnonzero(pref<=.1+1e-12);k=int(good[-1])+1 if len(good) else 0;ids=order[:k]
                    rows.append(dict(seed=s,p=p,c=c,t=t,n=n,upgraded=slot,compute=(slot+c*ck.sum())/n,coverage=k/n,approved_errors=int(loss[ids].sum()),approved_n=k,error_all=loss.mean(),human_per_100=100*(1-k/n)+3))
                    if s==SEEDS[0] and c==.10 and p==.95:
                        m1=min(t/2,.5-c*t);m0=.5-c*t-m1;im=m1*(.16*p-.02)+m0*.10;analytical=min(1,im/.06)
                        analytic.append(dict(t=t,m1=m1,m0=m0,expected_coverage=analytical,all_error=.16-im,mc_coverage=k/n,mc_error=loss.mean()))
        # Selective missingness and repeated independent calibration looks.
        for hide in [0,.1,.3,.5]:
            missing=(u[4]<np.where(base,min(.95,2*hide),hide/2));known=~missing
            variant.append(dict(seed=s,missing_parameter=hide,n=n,unresolved=int(missing.sum()),lower=(base&known).mean(),upper=((base&known)|missing).mean(),truth=base.mean(),complete_case_error=base[known].mean()))
        replicates=10000;events=r.random((replicates,10));t=np.arange(1,11)
        for label,levels in [('repeated',np.repeat(.05,10)),('spending',.05/(t*(t+1))),('bonferroni',np.repeat(.005,10))]:
            spend.append(dict(seed=s,rule=label,simulated_families=replicates,false_positive_rate=(events<levels).any(1).mean(),independent_exact=1-np.prod(1-levels)))
    for name,rs in [('receipt_capacity',rows),('receipt_exact_check',analytic),('missing_gold',variant),('sequential_audit',spend)]:export(name,rs)
def delayed():
    rows=[];ranks=[]
    for seed in SEEDS:
        r=np.random.default_rng(seed+4153);n=16000;eid=r.integers(0,1000,n);latent=r.normal(size=1000);t=np.arange(n)/n;x=r.normal(size=(n,3));v=x[:,0]+.6*x[:,1]+.3*latent[eid];p=1/(1+np.exp(-(-3.5+1.2*v+.65*(t>.7)*x[:,2])));y=r.random(n)<p
        feats=np.c_[x,v]; train=(t<.60)&(eid<800);test=(t>=.72)&(eid>=800); review=1/(1+np.exp(-(-1.2+1.5*v))); mature=r.random(n)<(.8-.45*(t>.5));sample=mature&(r.random(n)<review);incl=review*(.8-.45*(t>.5))
        for method,mask in [('complete_reference',train),('reviewed_only',train&sample),('propensity_weighted',train&sample)]:
            clf=LogisticRegression(max_iter=300).fit(feats[mask],y[mask],sample_weight=1/incl[mask] if method=='propensity_weighted' else None)
            pt=clf.predict_proba(feats[test])[:,1];label=y[test]
            for b in [.01,.05,.10]:
                ids=np.argsort(-pt)[:int(b*len(label))]
                rows.append(dict(seed=seed,method=method,capacity=b,fit_n=int(mask.sum()),test_n=int(test.sum()),positives=int(label.sum()),review_n=len(ids),precision=label[ids].mean(),recall=label[ids].sum()/label.sum(),brier=np.mean((pt-label)**2)))
        ranks.append(dict(seed=seed,full_rate=y[train].mean(),observed_rate=y[train&sample].mean(),ipw_rate=np.sum(y[train&sample]/incl[train&sample])/np.sum(1/incl[train&sample]),min_inclusion=incl[train].min()))
    export('transaction_simulated',rows);export('transaction_observation',ranks)
if __name__=='__main__':
    digits_factorial();capacity();delayed();print('digit/diffusion, receipt, audit, delayed-label cells complete')
