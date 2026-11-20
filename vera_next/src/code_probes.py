"""Run costed counterexample selection for a closed set of benign integer-list functions."""
import csv,hashlib,itertools,json,os,random,sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parents[1];BASE=Path(os.getenv('VERA_BASE',HERE.parent/'vera_execution'));sys.path.insert(0,str(BASE/'scripts'))
from code_transfer import make,SPECS,FUN
from code_sequential import new_inputs
from doc_inputs import key
RES=HERE/'results'
NEW=[
('turns','sum((a<b)!=(b<c) for a,b,c in zip(v,v[1:],v[2:]))'),
('run_start','sum(j==0 or v[j-1]!=x for j,x in enumerate(v))'),
('peak','sum(a<b and b>c for a,b,c in zip(v,v[1:],v[2:]))'),
('weighted_even','sum((j+1)*x for j,x in enumerate(v) if x%2==0)'),
('min_prefix','min([0]+[sum(v[:j+1]) for j in range(len(v))])'),
('max_prefix','max([0]+[sum(v[:j+1]) for j in range(len(v))])'),
('pair_distance','sum(abs(a-b) for a,b in zip(v,v[1:]))'),
('k_tail','sum(x for x in v[-k:] if x<0)'),
('unique_repeat','sum(v.count(x)>1 for x in set(v))'),
('mirror','sum(abs(a-b) for a,b in zip(v[:len(v)//2],reversed(v)))'),
('first_k','next((i+1 for i,x in enumerate(v) if x==k),0)'),
('pos_transitions','sum(a<=0<b for a,b in zip(v,v[1:]))')]
BUILTINS={'sum':sum,'zip':zip,'enumerate':enumerate,'min':min,'max':max,'range':range,'len':len,'abs':abs,'set':set,'reversed':reversed,'next':next,'any':any}
def compile_local(expr):return eval('lambda v,k: ('+expr+')',{'__builtins__':BUILTINS})
def bank(k):
    return [[k,-k,k+1,0],[-k-1,k,k,1,k+2,-2,0],[0,0,-k,k,-1,1],
            [k]*5+[-k,k],list(range(-k-1,k+2)),[9,-8,7,-6,5,-4,3,-2,1],
            [2,2,2,2,2,2],[k-1,k,k+1,k,k-1],[-3,-2,-4,-1,-7],
            [0,k,0,0,k,0,-k,0],[k+1,-1,k-1,k+2,1,k,-k,0,k+3],
            [4,4,3,3,2,2,1,1,-2,-2,0,0]]
def stress_tasks():
    rng=random.Random(6191);ret=[]
    for fi,(fam,expr) in enumerate(NEW):
        for j in range(16):
            k=rng.randint(2,7);alt=NEW[(fi+1+j%11)%12][1]
            variants=[expr,'('+expr+')+sum(x==k for x in v)', '('+expr+')+int(len(v)>7 and v[0]==v[1])',
                  '('+expr+')+sum(a<0 and b==0 for a,b in zip(v,v[1:]))',alt]
            rng.shuffle(variants)
            ret.append(dict(id='new-'+fam+'-'+str(j),family=fam,k=k,expr=variants,truth=expr,split='stress',public_inputs=[[],[0],[1,1]],evaluation_inputs=[]))
    return ret
BUILTINS['int']=int
def private(t):
    k=t['k'];used={tuple(v) for v in t['public_inputs']+t['evaluation_inputs']+bank(k)}
    if t['split']!='stress':used.update(map(tuple,new_inputs(t)))
    total=[];rng=random.Random(key('new-strict-64/'+t['id']))
    intended=[[5,5,-2,0,1,2,k,4,k],[2,-1,0,2,k,1],[k,k,2],[7,3,9,-1,1,0,5,1,k,3],[-1,0,k,1,1]]
    while len(total)<64:
        v=intended.pop(0) if intended else [rng.randint(-9,10) for i in range(rng.randint(1,15))]
        if tuple(v) in used:continue
        total.append(v);used.add(tuple(v))
    return total
def ranks_original(tasks):
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1);torch.set_num_interop_threads(1);parts=[torch.load(BASE/'data/code_features'/(str(i)+'.pt'),weights_only=True) for i in range(0,len(tasks),12)]
    x=torch.cat([p['state'] for p in parts]);z=torch.cat([p['logits'] for p in parts]);ix=torch.tensor([i for i,t in enumerate(tasks) if t['split']=='fit'])
    y=torch.tensor([r['hidden'] for r in tasks]).argmax(1);x=((x-x[ix].mean(0))/x[ix].std(0).clamp_min(.1)).clamp(-5,5)
    rankings={0:z.argsort(dim=1,descending=True).tolist()}
    for seed in [11,23,37,51,71]:
        def head():
            h=nn.Linear(x.shape[1],4);nn.init.zeros_(h.weight);nn.init.zeros_(h.bias);return h
        torch.manual_seed(seed);h=head()
        for stage in range(2):
            if stage:
                torch.manual_seed(seed+50);w=head();w.load_state_dict(h.state_dict());h=w
            opt=torch.optim.AdamW(h.parameters(),lr=.00035)
            for _ in range(96):
                a=ix[torch.randint(len(ix),(32,))];loss=F.cross_entropy(z[a]+h(x[a]),y[a]);opt.zero_grad();loss.backward();opt.step()
        rankings[seed]=(z+h(x)).argsort(dim=1,descending=True).tolist()
    return rankings
def init(t):
    k=t['k'];fs=[compile_local(i) for i in t['expr']]
    reference=compile_local(t['truth']);candidates=list(range(len(fs)));calls=unit=0;history=[]
    for at in (2,1,0):
        if len(candidates)==1:break
        v=t['public_inputs'][at];g=reference(v,k);unit+=len(candidates);calls+=1
        candidates=[a for a in candidates if fs[a](v,k)==g];history.append(at)
    return fs,reference,candidates,calls,unit,history
def query(t,prep,method,train_order):
    fs,reference,active,basecalls,baseeval,_=prep;active=list(active);k=t['k'];vectors=bank(k)
    # Cache all pre-screened candidate predictions. Do not read the reference until after commit.
    seen={};planning=execs=calls=0;remaining=list(range(len(vectors)));selected=[]
    def outputs(j,ids,plan):
        nonlocal planning,execs
        res=[]
        for a in ids:
            if (j,a) not in seen:
                seen[j,a]=fs[a](vectors[j],k)
                if plan:planning+=1
                else:execs+=1
            res.append(seen[j,a])
        return res
    while len(active)>1 and len(selected)<method[1]:
        mode=method[0]
        if mode=='repeat':
            v=t['public_inputs'][2];g=reference(v,k);calls+=1;execs+=len(active);active=[a for a in active if fs[a](v,k)==g];selected.append(-1);continue
        if mode=='adaptive':
            def split(j):
                hist=Counter(outputs(j,active,True)).values()
                return max(hist),sum(v*v for v in hist),j
            j=min(remaining,key=split)
            if len(set(outputs(j,active,True)))==1:break
        elif mode=='random':j=random.Random(key(t['id']+str(len(selected)))).choice(remaining)
        elif mode=='trained':j=next(v for v in train_order if v in remaining)
        else:j=remaining[0]
        pred=outputs(j,active,False);g=reference(vectors[j],k);calls+=1;active=[a for a,z in zip(active,pred) if z==g];remaining.remove(j);selected.append(j)
    return active,dict(calls=basecalls+calls,candidate_checks=baseeval+execs+planning,planning=planning,additional_truth=calls,extra_checks=execs+planning,unresolved=int(len(active)>1),survivors=len(active),probe_ids=','.join(map(str,selected)))
def main():
    tasks=make(include_inputs=True);evalset=stress_tasks();original={n:expr for n,_,expr in SPECS}
    for t in tasks:t['truth']=original[t['family']]
    prepared={t['id']:init(t) for t in tasks+evalset}
    for t in tasks:
        a=prepared[t['id']][2]
        assert set(a)==set(np.where(np.array(t['public']).prod(1))[0])
    fit=[t for t in tasks if t['split']=='fit'];ranking=[]
    def choose(order):
        left=corrected=0
        for t in fit:
            fs,ref,active,*_=prepared[t['id']];k=t['k']
            for j in order:
                if len(active)<2:break
                v=bank(k)[j];obs=ref(v,k);active=[a for a in active if fs[a](v,k)==obs]
            left+=len(active)>1;corrected+=len(active)
        return left,corrected
    for _ in range(2):
        ranking.append(min((j for j in range(12) if j not in ranking),key=lambda j:(choose(ranking+[j]),j)))
    ranking+=sorted(set(range(12))-set(ranking))
    (RES/'probe_menu.json').write_text(json.dumps(dict(order_fit_only=ranking,old_families=sorted(original),new_families=[s[0] for s in NEW])))
    rk=ranks_original(tasks);index={t['id']:i for i,t in enumerate(tasks)};records=[];truths=[]
    policies={'three_tests':('fixed',0),'repeat4':('repeat',1),'fixed4':('fixed',1),'fixed5':('fixed',2),'train4':('trained',1),'train5':('trained',2),'random5':('random',2),'adaptive4':('adaptive',1),'adaptive5':('adaptive',2)}
    old_prior=pd.read_csv(BASE/'results/code_predictions.csv')
    old_prior=old_prior[(old_prior.gate=='three_distinct') & (old_prior.policy.isin(['continued_SFT','frozen']))].set_index(['id','seed','policy'])
    for t in [t for t in tasks if t['split']=='test']+evalset:
        k=t['k'];isnew=t['split']=='stress';fs,ref,*_=prepared[t['id']]
        hidden=private(t);expected=[ref(v,k) for v in hidden];valid=[all(fn(v,k)==x for v,x in zip(hidden,expected)) for fn in fs]
        assert any(valid)
        replay31=None if isnew else [all(fn(v,k)==ref(v,k) for v in new_inputs(t)) for fn in fs]
        truths.append(dict(id=t['id'],family=t['family'],k=k,candidates=t['expr'],reference=t['truth'],hidden64=hidden,pass64=valid,old31=replay31,old31_bank_overlap=0 if isnew else len(set(map(tuple,bank(k))) & set(map(tuple,new_inputs(t))))))
        for nm,method in policies.items():
            active,cost=query(t,prepared[t['id']],method,ranking)
            for seed in ([0] if isnew else list(rk)):
                order=(list(range(len(fs))) if isnew else rk[seed][index[t['id']]])
                ch=next(a for a in order if a in active)
                if not isnew and nm=='three_tests':
                    prior=old_prior.loc[(t['id'],seed or 11,'continued_SFT' if seed else 'frozen')]
                    assert ch=='ABCD'.index(prior.choice)
                records.append(dict(cohort='new12' if isnew else 'original8',id=t['id'],family=t['family'],seed=seed,method=nm,choice=ch,ok64=int(valid[ch]),ok31=None if isnew else int(replay31[ch]),**cost))
    pd.DataFrame(records).to_csv(RES/'code_cases.csv',index=False)
    (RES/'code_hidden.jsonl').write_text(''.join(json.dumps(z)+'\n' for z in truths))
    df=pd.DataFrame(records);summary=df.groupby(['cohort','seed','method']).agg(n=('id','size'),correct=('ok64','sum'),correct31=('ok31','sum'),truth_calls=('calls','sum'),candidate_evals=('candidate_checks','sum'),planning=('planning','sum'),unresolved=('unresolved','sum')).reset_index()
    summary.loc[summary.cohort=='new12','correct31']=np.nan
    summary.to_csv(RES/'code_summary.csv',index=False);print(summary[summary.seed.isin([0,11])].to_string(index=False),flush=True)
if __name__=='__main__':main()
