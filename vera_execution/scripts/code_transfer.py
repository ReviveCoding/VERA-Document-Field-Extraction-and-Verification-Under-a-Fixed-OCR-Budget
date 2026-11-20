"""Benign closed-candidate code repair domain. Human-readable templates and executable unit checks."""
from pathlib import Path
import itertools,random,hashlib,json,csv,warnings,os
import numpy as np
from doc_inputs import ROOT,INPUT
SPECS=[
('sum','sum values then add k','sum(v)+k'),('size','length times k','len(v)*k'),('max','largest value plus k; empty starts at zero','max(v,default=0)+k'),('min','smallest value minus k; empty starts at zero','min(v,default=0)-k'),('absolute','sum absolute differences from k','sum(abs(x-k) for x in v)'),('count','count values equal to k','sum(x==k for x in v)'),('larger','count values strictly greater than k','sum(x>k for x in v)'),('parity','count values whose remainder modulo 2 matches k','sum(x%2==k%2 for x in v)'),('squares','sum squares plus k','sum(x*x for x in v)+k'),('first','first value plus k; empty starts at zero','(v[0] if v else 0)+k'),('last','last value minus k; empty starts at zero','(v[-1] if v else 0)-k'),('distinct','number of distinct values plus k','len(set(v))+k'),('positive','sum elements greater than k','sum(x for x in v if x>k)'),('negative','sum elements below k','sum(x for x in v if x<k)'),('clamp','sum values after replacing each value below k by k','sum(max(x,k) for x in v)'),('cap','sum values after capping each one at k','sum(min(x,k) for x in v)'),('evenindex','sum entries at even indices and add k','sum(v[::2])+k'),('oddindex','sum entries at odd indices and add k','sum(v[1::2])+k'),('distance','absolute difference between sum and k','abs(sum(v)-k)'),('sorted','count adjacent strict increases plus k','sum(x<y for x,y in zip(v,v[1:]))+k'),('range','range plus k; range of empty list is zero','(max(v)-min(v) if v else 0)+k'),('prefix','sum at most the first k values','sum(v[:k])'),('suffix','sum at most the last k values','sum(v[-k:])'),('weighted','index-weighted sum starting from one plus k','sum((i+1)*x for i,x in enumerate(v))+k')]
FUN=[eval('lambda v,k: '+s[2]) for s in SPECS]
def make(include_inputs=False):
    rows=[];r=random.Random(1307)
    for fam,(name,desc,expr) in enumerate(SPECS):
        split='fit' if fam%6 in (0,1,2) else 'dev' if fam%6==3 else 'test'
        for j in range(16):
            k=r.randint(2,7);public=[[],[0],[1,1]]; hidden=[[r.randrange(-7,9) for _ in range(r.randrange(0,10))] for _ in range(28)]+[[k],[k,k,1],[-3,k,8,7,1]]
            target=lambda v:FUN[fam](v,k); constant=target(public[0]); candidates=[(expr,target), (str(constant),lambda v:constant),('('+expr+') if len(v)<2 else ('+expr+')+1',lambda v:target(v) if len(v)<2 else target(v)+1)]
            others=[i for i in range(len(SPECS)) if i!=fam and any(FUN[i](v,k)!=target(v) for v in hidden)]
            alt=r.choice(others)
            candidates.append((SPECS[alt][2],lambda v:FUN[alt](v,k))); r.shuffle(candidates)
            checks=[[int(fn(v)==target(v)) for v in public] for _,fn in candidates];gold=[int(all(fn(v)==target(v) for v in hidden)) for _,fn in candidates]
            assert sum(gold)==1
            choices='\n'.join('ABCD'[i]+') '+text for i,(text,_) in enumerate(candidates))
            prompt=f'Choose the Python return expression that implements this specification. v is a list of integers, k={k}. Requirement: {desc}.\n{choices}\nReply with A, B, C, or D.'
            rows.append(dict(id=f'{name}-{j}',family=name,k=k,split=split,prompt=prompt,expr=[x[0] for x in candidates],public=checks,hidden=gold))
            if include_inputs:
                rows[-1].update(public_inputs=public, evaluation_inputs=hidden)
    return rows
def export(name,rows):
    with (ROOT/'results'/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    import torch
    from torch import nn
    from torch.nn import functional as F
    from transformers import AutoTokenizer,LlamaForCausalLM
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    rows=make(); (ROOT/'results'/'code_tasks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    p=str(INPUT/'model');tok=AutoTokenizer.from_pretrained(p,local_files_only=True);tok.padding_side='left'
    m=LlamaForCausalLM.from_pretrained(ROOT/'data'/'text_model',local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    letters=[]
    for l in 'ABCD':
        ids=tok.encode(' '+l,add_special_tokens=False);assert len(ids)==1;letters.append(ids[0])
    states=[];logits=[]
    with torch.inference_mode():
        for i in range(0,len(rows),12):
            cp=ROOT/'data'/'code_features';cp.mkdir(exist_ok=True);file=cp/(str(i)+'.pt')
            if file.exists():
                item=torch.load(file,weights_only=True);states.append(item['state']);logits.append(item['logits']);continue
            msgs=['<|im_start|>User: '+r['prompt']+'<end_of_utterance>\nAssistant:' for r in rows[i:i+12]]
            b=tok(msgs,padding=True,pad_to_multiple_of=16,return_tensors='pt');h=m.model(**b,use_cache=False).last_hidden_state[:,-1].float()
            z=h @ m.lm_head.weight[letters].float().T
            states.append(h);logits.append(z);temp=file.with_suffix('.tmp');torch.save({'state':h.clone(),'logits':z.clone()},temp);temp.replace(file)
            if i%60==0:print('encoded code',i+len(msgs),'/',len(rows),flush=True)
    x=torch.cat(states).clone();base=torch.cat(logits).clone();del m
    gold=torch.tensor([r['hidden'] for r in rows],dtype=torch.float32); pub=torch.tensor([np.asarray(r['public']).T.tolist() for r in rows],dtype=torch.float32)
    fit=torch.tensor([i for i,r in enumerate(rows) if r['split']=='fit']);test=torch.tensor([i for i,r in enumerate(rows) if r['split']=='test'])
    mean=x[fit].mean(0);std=x[fit].std(0).clamp_min(.1);x=((x-mean)/std).clamp(-5,5)
    metrics=[];raw=[]
    for seed in [11,23,37,51,71]:
        def head():
            w=nn.Linear(x.shape[1],4,bias=True);nn.init.zeros_(w.weight);nn.init.zeros_(w.bias);return w
        torch.manual_seed(seed);h=head();opt=torch.optim.AdamW(h.parameters(),lr=.00035)
        for step in range(96):
            ids=fit[torch.randint(len(fit),(32,))];loss=F.cross_entropy(base[ids]+h(x[ids]),gold[ids].argmax(1));opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():ref=(base+h(x)).log_softmax(1)
        predictions={'frozen':base.detach(),'SFT':ref.detach()}
        for mode in ['continued_SFT','DPO_gold','DPO_public','GRPO_gold','GRPO_public']:
            torch.manual_seed(seed+50);w=head();w.load_state_dict(h.state_dict());opt=torch.optim.AdamW(w.parameters(),lr=.00035)
            reward=pub[:,0] if 'public' in mode else gold
            for step in range(96):
                ids=fit[torch.randint(len(fit),(32,))];lp=(base[ids]+w(x[ids])).log_softmax(1);rr=reward[ids]
                if mode=='continued_SFT': loss=F.nll_loss(lp,gold[ids].argmax(1))
                elif mode.startswith('DPO'):
                    ranks=rr+.001*torch.rand_like(rr);win=ranks.argmax(1,keepdim=True);lose=ranks.argmin(1,keepdim=True);rel=lp-ref[ids]
                    mask=(rr.max(1).values>rr.min(1).values)
                    loss=-F.logsigmoid(.2*(rel.gather(1,win)-rel.gather(1,lose)))[mask].mean() if mask.any() else lp.sum()*0
                else:
                    acts=torch.multinomial(lp.detach().exp(),6,replacement=True);rwd=rr.gather(1,acts);adv=(rwd-rwd.mean(1,keepdim=True))/(rwd.std(1,keepdim=True,unbiased=False)+1e-5)
                    loss=-(adv.detach()*lp.gather(1,acts)).mean()+.03*(lp.exp()*(lp-ref[ids])).sum(1).mean()
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():predictions[mode]=(base+w(x)).detach()
        for mode,z in predictions.items():
            for gate,mask in [('none',torch.ones_like(gold)),('one_public',pub[:,0]),('copied_public',pub[:,0]*pub[:,0]*pub[:,0]),('three_distinct',pub.prod(1))]:
                chosen=z.masked_fill(mask==0,-1e6).argmax(1);idx=test;pred=chosen[idx]
                checks=gold[idx,pred].numpy();pubpass=pub[idx,0,pred].numpy()
                metrics.append(dict(seed=seed,policy=mode,gate=gate,n=len(idx),correct=int(checks.sum()),hidden_pass=checks.mean(),public_pass=pubpass.mean()))
                for i,c,v in zip(idx.tolist(),pred.tolist(),checks.tolist()):raw.append(dict(seed=seed,policy=mode,gate=gate,id=rows[i]['id'],family=rows[i]['family'],choice='ABCD'[c],correct=int(v)))
    export('code_posttraining',metrics);export('code_predictions',raw);print('completed',len(rows),len(metrics),flush=True)
if __name__=='__main__':main()
