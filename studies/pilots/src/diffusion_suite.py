"""Actual tiny class-conditional DDPM noise training and DDIM sampling on 8x8 digits.
INT8 uses real dynamic-quantized CPU Linear operators. W4 PTQ/QAT is fake weight
quantization in FP32 storage: NO int4 deployment, speed or memory claim.
Generated class agreement is a classifier proxy, NOT human image quality.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import copy,io,time,warnings,json
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from common import *
from digits_suite import split_ids,MLP
from datetime import datetime,timezone
torch.set_num_threads(2)
class FakeW4Linear(nn.Linear):
    def forward(self,x):
        scale=self.weight.detach().abs().amax(1,keepdim=True).clamp_min(1e-8)/7
        quant=torch.round(self.weight/scale).clamp(-7,7)*scale
        w=self.weight+(quant-self.weight).detach()
        return F.linear(x,w,self.bias)
def fake4(m):
    for name,ch in list(m.named_children()):
        if isinstance(ch,nn.Linear):
            q=FakeW4Linear(ch.in_features,ch.out_features,bias=ch.bias is not None);q.load_state_dict(ch.state_dict());setattr(m,name,q)
        else:fake4(ch)
    return m
class Denoiser(nn.Module):
    def __init__(self):
        super().__init__();self.label=nn.Embedding(10,16);self.net=nn.Sequential(nn.Linear(96,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,64));self.register_buffer('freq',torch.exp(torch.linspace(0,7,8)))
    def forward(self,x,t,y):
        phase=(t.float()[:,None]/100)*self.freq[None,:];te=torch.cat([phase.sin(),phase.cos()],1)
        return self.net(torch.cat([x,te,self.label(y)],1))
def schedule():
    x=torch.linspace(0,100,101);ab=torch.cos(((x/100+.008)/(1+.008))*torch.pi/2)**2;ab/=ab[0].clone();betas=(1-ab[1:]/ab[:-1]).clamp(.0001,.999)
    return torch.cumprod(1-betas,0)
AB=schedule()
def fit(m,x,y,seed,steps):
    torch.manual_seed(seed);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=1e-5);m.train()
    for _ in range(steps):
        ix=torch.randint(len(x),(128,));t=torch.randint(0,100,(128,));eps=torch.randn(128,64);a=AB[t,None];xt=a.sqrt()*x[ix]+(1-a).sqrt()*eps
        opt.zero_grad();loss=F.mse_loss(m(xt,t,y[ix]),eps);loss.backward();opt.step()
    return m.eval()
@torch.no_grad()
def sample(m,seed,n=200):
    torch.manual_seed(seed);x=torch.randn(n,64);y=torch.arange(n)%10;ts=np.linspace(99,0,40).astype(int)
    for j,t in enumerate(ts):
        a=AB[t];pred=m(x,torch.full((n,),int(t)),y);x0=((x-(1-a).sqrt()*pred)/a.sqrt()).clamp(-1,1)
        ap=AB[ts[j+1]] if j+1<len(ts) else torch.tensor(1.);x=ap.sqrt()*x0+(1-ap).sqrt()*pred
    return ((x.clamp(-1,1)+1)/2).numpy(),y.numpy()
def byte_count(m):
    b=io.BytesIO();torch.save(m.state_dict(),b);return len(b.getvalue())
def run(seed):
    raw=load_digits();train,_,_,test=split_ids(seed);x=torch.tensor(raw.data[train]/8-1,dtype=torch.float32);y=torch.tensor(raw.target[train]);xt=torch.tensor(raw.data[test]/8-1,dtype=torch.float32);yt=torch.tensor(raw.target[test])
    torch.manual_seed(seed);base=fit(Denoiser(),x,y,seed+12000,1600)
    baseline_more=fit(copy.deepcopy(base),x,y,seed+13000,250);q4ptq=fake4(copy.deepcopy(base));q4qat=fit(fake4(copy.deepcopy(base)),x,y,seed+13000,250)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');q8=torch.ao.quantization.quantize_dynamic(copy.deepcopy(base),{nn.Linear},dtype=torch.qint8)
    teacher=MLP([64,128,64,10]);teacher.load_state_dict(torch.load(ROOT/'models'/f'digits_{seed}.pt',weights_only=True)['teacher']);teacher.eval()
    models={'fp32':base,'int8_PTQ_actual':q8,'W4_PTQ_simulated':q4ptq,'W4_QAT_simulated':q4qat,'fp32_matched_extra_steps':baseline_more};rows=[];gen={};den=[]
    for name,m in models.items():
        for t in [10,30,60,90]:
            torch.manual_seed(seed+15000+t);eps=torch.randn_like(xt);a=AB[t];noisy=a.sqrt()*xt+(1-a).sqrt()*eps
            with torch.no_grad():p=m(noisy,torch.full((len(xt),),t),yt);rec=((noisy-(1-a).sqrt()*p)/a.sqrt()).clamp(-1,1)
            den.append({'seed':seed,'model':name,'timestep':t,'noise_mse':float(F.mse_loss(p,eps)),'x0_mse':float(F.mse_loss(rec,xt))})
        start=time.perf_counter();gx,gy=sample(m,seed+16000);elapsed=time.perf_counter()-start
        with torch.no_grad():pred=teacher(torch.tensor(gx)).argmax(1).numpy()
        gen[name]=gx;rows.append({'seed':seed,'model':name,'generated_class_agreement_proxy':float(np.mean(pred==gy)),'sample_seconds_200':elapsed,'state_dict_bytes':byte_count(m),'native_quantized':name=='int8_PTQ_actual','quantization_scope':'FP32 fake W4 weights, no packed int4 kernels' if name.startswith('W4') else name})
    np.savez_compressed(ROOT/'results'/f'E6_generated_arrays_{seed}.npz',**gen,requested_labels=gy)
    torch.save({'state_dict':base.state_dict(),'train_steps':1600,'class_conditioned':True,'seed':seed},ROOT/'models'/f'diffusion_{seed}.pt')
    save(f'E6_diffusion_seed_{seed}.json',{'denoising':den,'sampling':rows});print('diffusion',seed,'done',flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--summarize',action='store_true');a=p.parse_args()
    path=ROOT/'protocol'/'diffusion_details.json'
    if not path.exists():path.write_text(json.dumps({'recorded_before_run_utc':datetime.now(timezone.utc).isoformat(),'train_steps':1600,'equal_extra_finetune_steps':250,'architecture':'class-conditional MLP noise predictor 96-128-128-64;100 cosine diffusion timesteps','sampling':'40-step deterministic DDIM;200 examples per seed/model','conditions':'FP32,actual dynamicINT8,simulatedW4PTQ,simulatedW4QAT,FP32equal-extra-training','primary_endpoint':'held-out denoising noise MSE at t10/30/60/90','secondary':'class agreement by an imperfect separately-trained classifier, not human gold'},indent=2))
    if a.summarize:
        den=[];rows=[]
        for s in SEEDS:
            d=json.loads((ROOT/'results'/f'E6_diffusion_seed_{s}.json').read_text());den+=d['denoising'];rows+=d['sampling']
        save('E6_denoising_raw.json',den);save('E6_sampling_raw.json',rows);save('E6_denoising_summary.json',summarize(den,['model','timestep'],['noise_mse','x0_mse']));save('E6_sampling_summary.json',summarize(rows,['model'],['generated_class_agreement_proxy','sample_seconds_200','state_dict_bytes']))
    else:
        for s in [a.seed] if a.seed is not None else SEEDS:run(s)
