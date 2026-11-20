"""Limited-gold-audit extension of mechanistic residual learning to noisy verifier risk.
Synthetic verifier environment, not a financial/LLM benchmark. Every baseline
gets the identical audited gold subset; proxy-dependent methods additionally
use 8000 cheaper proxy-labelled cases. No certificate claim in this experiment.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import json
from datetime import datetime,timezone
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from common import *
from synthetic_suite import judge_data

def fit_offset(x,p,y,l2=1.):
    xx=np.c_[np.ones(len(x)),x];offset=logit(np.clip(p,1e-5,1-1e-5));pen=np.r_[0.,np.ones(x.shape[1])]
    def fun(b):
        v=offset+xx@b;prob=expit(v);loss=np.mean(np.logaddexp(0,v)-y*v)+l2*np.sum(pen*b*b)/(2*len(y));grad=xx.T@(prob-y)/len(y)+l2*pen*b/len(y);return loss,grad
    out=minimize(fun,np.zeros(xx.shape[1]),jac=True,method='L-BFGS-B');assert out.success;return out.x

def run():
    pth=ROOT/'protocol'/'residual_audit_extension.json'
    if not pth.exists():pth.write_text(json.dumps({'before_run_utc':datetime.now(timezone.utc).isoformat(),'purpose':'Test action-conditional residual correction of a cheap imperfect verifier with a limited gold audit budget','new_seeds_offset':170000,'proxy_train_n':8000,'audit_train_n':[200,600,1800],'test_n_per_distribution':5000,'baselines':['proxy only','gold logistic','gold HistGB','proxy-logit fixed offset plus fitted intercept','proxy-logit fixed offset plus action/precision/context residual'],'endpoints':['Brier','ECE','NLL'],'no_guarantees':'No novelty priority, no risk bound, no LLM/fraud outcome claim'},indent=2))
    rows=[]
    for seed in SEEDS:
        s=seed+170000;x,y,z=judge_data(8000,s);proxy=HistGradientBoostingClassifier(max_iter=100,max_depth=3,l2_regularization=3,random_state=seed).fit(x,z)
        xa,ya,za=judge_data(2000,s+1000);pa=proxy.predict_proba(xa)[:,1];scaler=StandardScaler().fit(xa);xs=scaler.transform(xa)
        for n in [200,600,1800]:
            b0=fit_offset(xs[:n,:0],pa[:n],ya[:n]);br=fit_offset(xs[:n],pa[:n],ya[:n]);lr=LogisticRegression(C=1,max_iter=300).fit(xs[:n],ya[:n]);hg=HistGradientBoostingClassifier(max_iter=100,max_depth=3,l2_regularization=3,random_state=seed).fit(xa[:n],ya[:n])
            for shift in [False,True]:
                xt,yt,zt=judge_data(5000,s+3000,shift);ps=proxy.predict_proba(xt)[:,1];xts=scaler.transform(xt)
                methods={'proxy_only':ps,'gold_logistic':lr.predict_proba(xts)[:,1],'gold_HistGB':hg.predict_proba(xt)[:,1],'global_offset':expit(logit(np.clip(ps,1e-5,1-1e-5))+b0[0]),'action_conditional_residual':expit(logit(np.clip(ps,1e-5,1-1e-5))+np.c_[np.ones(len(xt)),xts]@br)}
                for name,p in methods.items():rows.append({'seed':seed,'audit_n':n,'distribution':'shift' if shift else 'iid','method':name,**binary_metrics(yt,p)})
    save('E8_audited_residual_raw.json',rows);save('E8_audited_residual_summary.json',summarize(rows,['audit_n','distribution','method'],['brier','ece','logloss','accuracy']))
if __name__=='__main__':run();print('Audited residual experiment complete')
