"""Real-image microbenchmark: sklearn/UCI optical digits (not a pretrained VLM).
Structured text claims are decoded class assertions, not learned language generation.
Partitions are original-image disjoint before noise augmentation.
All serving-budget costs are explicit simulation units, not hardware latency.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import copy,io,time,warnings,json
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesRegressor
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.ndimage import gaussian_filter
from common import *
torch.set_num_threads(2)
class MLP(nn.Module):
    def __init__(self,widths):
        super().__init__();ls=[]
        for j,(a,b) in enumerate(zip(widths[:-1],widths[1:])):
            ls.append(nn.Linear(a,b))
            if j<len(widths)-2:ls.append(nn.ReLU())
        self.net=nn.Sequential(*ls)
    def forward(self,x):return self.net(x)
def split_ids(seed):
    y=load_digits().target;ids=np.arange(len(y));train,rest=train_test_split(ids,test_size=.55,stratify=y,random_state=seed)
    risk,rest=train_test_split(rest,train_size=360,stratify=y[rest],random_state=seed+1)
    cal,test=train_test_split(rest,train_size=270,stratify=y[rest],random_state=seed+2)
    sets=[set(z.tolist()) for z in [train,risk,cal,test]]
    for i in range(4):
        for j in range(i):assert not sets[i]&sets[j]
    return train,risk,cal,test

def corrupt(x,seed,severity=.2):
    r=np.random.default_rng(seed);z=np.clip(x+r.normal(0,severity,x.shape),0,1).astype('float32')
    if severity>.3:
        z=z.reshape(-1,8,8);mask=r.random(len(z))<.45;z[mask,2:4,:]*=.2;z=z.reshape(-1,64)
    return z

def fit_model(model,x,y,seed,epochs=55,teacher=None):
    torch.manual_seed(seed);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=1e-4);tx=torch.tensor(x);ty=torch.tensor(y,dtype=torch.long)
    if teacher is not None:
        teacher.eval()
        with torch.no_grad():soft=teacher(tx).softmax(-1) # recomputed below with temperature 2
        with torch.no_grad():soft=(teacher(tx)/2).softmax(-1)
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(tx)).split(128):
            opt.zero_grad();out=model(tx[ix]);loss=F.cross_entropy(out,ty[ix])
            if teacher is not None:loss=.5*loss+2.*F.kl_div(F.log_softmax(out/2,-1),soft[ix],reduction='batchmean')
            loss.backward();opt.step()
    model.eval();return model

def prob(model,x):
    with torch.no_grad():return model(torch.tensor(x,dtype=torch.float32)).softmax(-1).numpy()
def metrics(y,p):
    loss=(p.argmax(1)!=y);confidence=p.max(1)
    return {'accuracy':float(1-loss.mean()),'nll':float(-np.log(np.clip(p[np.arange(len(y)),y],1e-8,1)).mean()),'confidence_ece':ece((~loss).astype(float),confidence)}
def risk_features(x,p):
    sp=np.sort(p,1);ent=-(p*np.log(p+1e-8)).sum(1);im=x.reshape(-1,8,8)
    return np.c_[p,ent,sp[:,-1]-sp[:,-2],x.mean(1),x.std(1),np.abs(np.diff(im,axis=1)).mean((1,2)),np.abs(np.diff(im,axis=2)).mean((1,2))].astype('float32')
def action_probs(student,teacher,x):
    p=prob(student,x);t=prob(teacher,x);smooth=gaussian_filter(x.reshape(-1,8,8),sigma=(0,.45,.45)).reshape(-1,64).astype('float32');ens=.5*t+.5*prob(teacher,smooth)
    return np.stack([p,t,ens],1)
def model_bytes(model):
    b=io.BytesIO();torch.save(model.state_dict(),b);return len(b.getvalue())
def latency(models,x):
    out=[];torch.set_num_threads(1)
    for batch in [1,32]:
        xx=torch.tensor(x[:batch]);t={k:[] for k in models}
        with torch.inference_mode():
            for m in models.values():
                for _ in range(25):m(xx)
            for rep in range(160):
                order=list(models) if rep%2==0 else list(models)[::-1]
                for k in order:
                    start=time.perf_counter_ns();models[k](xx);t[k].append((time.perf_counter_ns()-start)/1e6)
        for k,v in t.items():out.append({'model':k,'batch':batch,'p50_ms':float(np.quantile(v,.5)),'p95_ms':float(np.quantile(v,.95)),'state_dict_bytes':model_bytes(models[k]),'threads':1})
    torch.set_num_threads(2);return out

def allocate(risks,entropy,method,budget_per_item=2.):
    n=len(risks);cost=np.array([1.,3.,5.]);a=np.zeros(n,dtype=int);budget=budget_per_item*n
    if method=='cheap':return a,0.
    if method=='teacher_all':return np.ones(n,dtype=int),0.
    if method=='entropy_cascade':a[np.argsort(-entropy)[:int((budget-n)//2)]]=1;return a,0.
    if method=='risk_greedy':
        remaining=budget-n
        while True:
            candidates=[]
            for i in range(n):
                for j in range(a[i]+1,3):
                    delta=cost[j]-cost[a[i]];gain=risks[i,a[i]]-risks[i,j]
                    if delta<=remaining and gain>0:candidates.append((gain/delta,i,j,delta))
            if not candidates:break
            _,i,j,d=max(candidates);a[i]=j;remaining-=d
        return a,0.
    assert method=='risk_milp'
    constraints=np.r_[np.kron(np.eye(n),np.ones((1,3))),np.tile(cost,n)[None,:]];lb=np.r_[np.ones(n),-np.inf];ub=np.r_[np.ones(n),budget]
    start=time.perf_counter();res=milp(risks.flatten(),integrality=np.ones(n*3),bounds=Bounds(0,1),constraints=LinearConstraint(constraints,lb,ub),options={'time_limit':3.});elapsed=time.perf_counter()-start
    if res.x is None:raise RuntimeError('No MILP solution')
    a=res.x.reshape(n,3).argmax(1);assert np.sum(cost[a])<=budget+1e-5
    return a,elapsed

def train_policies(features,losses,seed):
    torch.manual_seed(seed);x=torch.tensor(features);cost=torch.tensor([1.,3.,5.,0.]);u=np.c_[1.-4*losses,np.zeros(len(losses))]-.05*cost.numpy()[None,:]
    u[:,-1]=-.25;utils=torch.tensor(u,dtype=torch.float32);best=utils.argmax(1);worst=utils.argmin(1)
    ref=MLP([features.shape[1],32,4]);opt=torch.optim.AdamW(ref.parameters(),lr=.003)
    for _ in range(300):
        ix=torch.randint(len(x),(128,));opt.zero_grad();loss=F.cross_entropy(ref(x[ix]),best[ix]);loss.backward();opt.step()
    ref.eval()
    with torch.no_grad():ref_log=ref(x).log_softmax(-1)
    models={}
    for name in ['continued_SFT','SFT_plus_DPO','SFT_plus_group_relative_PG']:
        torch.manual_seed(seed+101);m=copy.deepcopy(ref);opt=torch.optim.AdamW(m.parameters(),lr=.001)
        for _ in range(300):
            ix=torch.randint(len(x),(128,));out=m(x[ix]);lp=out.log_softmax(-1);opt.zero_grad()
            if name=='continued_SFT':loss=F.cross_entropy(out,best[ix])
            elif name=='SFT_plus_DPO':
                w=best[ix];l=worst[ix];r=torch.arange(len(ix));ratio=lp[r,w]-lp[r,l]-(ref_log[ix][r,w]-ref_log[ix][r,l]);loss=-F.logsigmoid(.3*ratio).mean()
            else:
                samples=torch.multinomial(lp.exp(),4,replacement=True);rewards=utils[ix].gather(1,samples);adv=(rewards-rewards.mean(1,keepdim=True))/(rewards.std(1,keepdim=True,unbiased=False)+1e-6);chosen=lp.gather(1,samples)
                kl=(lp.exp()*(lp-ref_log[ix])).sum(1).mean();loss=-(adv.detach()*chosen).mean()+.03*kl
            loss.backward();opt.step()
        m.eval();models[name]=m
    return models

def run(seed):
    raw=load_digits();X=(raw.data/16).astype('float32');y=raw.target;train,risk,cal,test=split_ids(seed)
    save(f'E5_split_{seed}.json',{'train':train.tolist(),'risk_fit':risk.tolist(),'calibration':cal.tolist(),'test':test.tolist(),'original_image_disjoint':True})
    xtr=np.concatenate([corrupt(X[train],seed+100+j,s) for j,s in enumerate([0,.12,.25])]);ytr=np.tile(y[train],3)
    torch.manual_seed(seed);teacher=fit_model(MLP([64,128,64,10]),xtr,ytr,seed,70)
    torch.manual_seed(seed+1);student=fit_model(MLP([64,32,10]),xtr,ytr,seed+2,55)
    torch.manual_seed(seed+1);kd=fit_model(MLP([64,32,10]),xtr,ytr,seed+2,55,teacher)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');q=torch.ao.quantization.quantize_dynamic(copy.deepcopy(kd),{nn.Linear},dtype=torch.qint8)
    modelrows=[]
    for name,m in [('teacher_fp32',teacher),('student_CE_fp32',student),('student_KD_fp32',kd),('student_KD_int8',q)]:
        for condition,s in [('clean',0),('iid_noise',.2),('noise_occlusion_shift',.5)]:
            xt=corrupt(X[test],seed+1000,s);modelrows.append({'seed':seed,'condition':condition,'model':name,**metrics(y[test],prob(m,xt))})
    lat=[{'seed':seed,**r} for r in latency({'student_fp32':kd,'student_int8':q},X[test])]
    # Training risk head uses only separate risk-fit images; actions are outcomes, not observable features.
    xr=np.concatenate([corrupt(X[risk],seed+200+j,s) for j,s in enumerate([.05,.15,.25,.35])]);yr=np.tile(y[risk],4)
    pr=action_probs(kd,teacher,xr);fr=risk_features(xr,pr[:,0]);lr=(pr.argmax(2)!=yr[:,None]).astype(float)
    risk_model=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=15,max_depth=8,n_jobs=2,random_state=seed).fit(fr,lr)
    policies=train_policies(fr,lr,seed)
    routes=[];policyrows=[];certrows=[];condition_cache={};costs=np.array([1.,3.,5.])
    for condition,s in [('clean',0),('iid_noise',.2),('noise_occlusion_shift',.5)]:
        xt=corrupt(X[test],seed+1000,s);pt=action_probs(kd,teacher,xt);ft=risk_features(xt,pt[:,0]);lt=(pt.argmax(2)!=y[test,None]).astype(float);rt=np.clip(risk_model.predict(ft),0,1);entropy=-(pt[:,0]*np.log(pt[:,0]+1e-8)).sum(1)
        condition_cache[condition]=(lt,rt,pt)
        for method in ['cheap','teacher_all','entropy_cascade','risk_greedy','risk_milp']:
            acts=[];solve=0.
            for start in range(0,len(test),32):
                a,t=allocate(rt[start:start+32],entropy[start:start+32],method);acts.extend(a);solve+=t
            acts=np.array(acts);loss=lt[np.arange(len(test)),acts];routes.append({'seed':seed,'condition':condition,'method':method,'accuracy':float(1-loss.mean()),'tool_cost_per_item':float(costs[acts].mean()),'teacher_or_ensemble_fraction':float(np.mean(acts>0)),'solve_ms_per_item':1000*solve/len(test),'predicted_error':float(rt[np.arange(len(test)),acts].mean()),'tool_budget_satisfied':bool(costs[acts].sum()<=2*len(test))})
        for name,m in policies.items():
            with torch.no_grad():actions=m(torch.tensor(ft)).argmax(1).numpy()
            accept=actions<3;chosen=np.minimum(actions,2);errors=lt[np.arange(len(test)),chosen];utility=np.where(accept,1-4*errors-.05*costs[chosen],-.25)
            policyrows.append({'seed':seed,'condition':condition,'policy':name,'coverage':float(accept.mean()),'selective_error':float(errors[accept].mean()) if accept.any() else None,'tool_cost_per_item':float(np.where(accept,costs[chosen],0).mean()),'utility':float(utility.mean())})
    # Pointwise risk certification ONLY; batch-adaptive routing above is deliberately not certified here.
    xc=corrupt(X[cal],seed+500,.2);pc=action_probs(kd,teacher,xc);fc=risk_features(xc,pc[:,0]);lc=(pc[:,0].argmax(1)!=y[cal]).astype(int);rc=risk_model.predict(fc)[:,0];certificate,grid=certify(rc,lc)
    save(f'E5_certificate_{seed}.json',{'certificate':certificate,'grid':grid,'assumptions':'fixed cheap model, original-image independent calibration, IID mixture; no guarantee for shifted distribution or batch-coupled MILP policy'})
    for condition,(lt,rt,pt) in condition_cache.items():
        accept=rt[:,0]<=certificate['threshold'] if certificate else np.zeros(len(test),bool)
        certrows.append({'seed':seed,'condition':condition,'coverage':float(accept.mean()),'selective_error':float(lt[accept,0].mean()) if accept.any() else None,'certified_calibration_bound':certificate['upper_bound'] if certificate else None})
    torch.save({'teacher':teacher.state_dict(),'student':kd.state_dict(),'seed':seed},ROOT/'models'/f'digits_{seed}.pt')
    np.savez_compressed(ROOT/'results'/f'E5_action_table_{seed}.npz',features=fr,losses=lr,**{c+'_losses':v[0] for c,v in condition_cache.items()},**{c+'_risk_predictions':v[1] for c,v in condition_cache.items()},test_ids=test)
    out={'models':modelrows,'latency':lat,'routing':routes,'policies':policyrows,'certification':certrows};save(f'E5_seed_{seed}.json',out);return out

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int);a.add_argument('--summarize',action='store_true');args=a.parse_args()
    if args.summarize:
        result={k:[] for k in ['models','latency','routing','policies','certification']}
        for seed in SEEDS:
            d=json.loads((ROOT/'results'/f'E5_seed_{seed}.json').read_text())
            for k in result:result[k]+=d[k]
        save('E5_all_raw.json',result)
        specs={'models':(['condition','model'],['accuracy','nll','confidence_ece']),'latency':(['model','batch'],['p50_ms','p95_ms','state_dict_bytes']),'routing':(['condition','method'],['accuracy','tool_cost_per_item','teacher_or_ensemble_fraction','solve_ms_per_item']),'policies':(['condition','policy'],['coverage','selective_error','utility','tool_cost_per_item']),'certification':(['condition'],['coverage','selective_error','certified_calibration_bound'])}
        for k,(g,m) in specs.items():save('E5_'+k+'_summary.json',summarize(result[k],g,m))
    else:
        for seed in [args.seed] if args.seed is not None else SEEDS:
            t=time.time();run(seed);print('digits seed',seed,'completed in',round(time.time()-t,2),'sec',flush=True)
