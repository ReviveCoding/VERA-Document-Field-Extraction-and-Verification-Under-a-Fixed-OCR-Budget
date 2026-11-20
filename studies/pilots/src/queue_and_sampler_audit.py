"""Discrete-event resource queue and diffusion sampler failure diagnosis.
Queue service times are simulated units, not CPU measurements or factory data.
Sampler comparison is a post-hoc diagnostic; original 40-step DDIM run preserved.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import json,time,copy,warnings
from datetime import datetime,timezone
import numpy as np,torch
from torch import nn
from common import *
from digits_suite import allocate,MLP
from diffusion_suite import Denoiser,AB,sample

def fifo_queue(arrivals,service,servers=2):
    ready=np.zeros(servers);finish=np.zeros(len(arrivals))
    for i,t in enumerate(arrivals):
        j=int(np.argmin(ready));finish[i]=max(t,ready[j])+service[i];ready[j]=finish[i]
    return finish

def run_queue():
    rows=[];cost=np.array([1.,3.,5.])
    for seed in SEEDS:
        table=np.load(ROOT/'results'/f'E5_action_table_{seed}.npz');r=np.random.default_rng(seed+22000)
        for condition in ['iid_noise','noise_occlusion_shift']:
            losses=table[condition+'_losses'];risks=table[condition+'_risk_predictions'];n=len(losses)
            # No cheap entropy saved: use predicted cheap error as a scalar uncertainty cascade.
            allactions={}
            for name in ['cheap','teacher_all','entropy_cascade','risk_greedy','risk_milp']:
                a=[]
                for i in range(0,n,32):a.extend(allocate(risks[i:i+32],risks[i:i+32,0],name)[0])
                allactions[name]=np.asarray(a)
            for rate in [.6,1.3]:
                arrival=np.cumsum(r.exponential(1/rate,n));common_jitter=r.lognormal(-.5*.15**2,.15,n)
                for method,a in allactions.items():
                    service=cost[a]*common_jitter;finish=fifo_queue(arrival,service);flow=finish-arrival;name='risk_scalar_cascade' if method=='entropy_cascade' else method
                    rows.append({'seed':seed,'condition':condition,'arrival_rate':rate,'method':name,'accuracy':float(1-losses[np.arange(n),a].mean()),'mean_flow_time_simunits':float(flow.mean()),'p95_flow_time_simunits':float(np.quantile(flow,.95)),'deadline_miss_rate':float(np.mean(flow>6)),'mean_service_simunits':float(service.mean())})
    save('E7_queue_raw.json',rows);save('E7_queue_summary.json',summarize(rows,['condition','arrival_rate','method'],['accuracy','mean_flow_time_simunits','p95_flow_time_simunits','deadline_miss_rate','mean_service_simunits']))
@torch.no_grad()
def ddpm(m,seed,n=200):
    torch.manual_seed(seed);x=torch.randn(n,64);y=torch.arange(n)%10
    for t in range(99,-1,-1):
        a=AB[t];ap=AB[t-1] if t else torch.tensor(1.);alpha=a/ap;beta=1-alpha;eps=m(x,torch.full((n,),t),y);x0=((x-(1-a).sqrt()*eps)/a.sqrt()).clamp(-1,1)
        mean=ap.sqrt()*beta/(1-a)*x0+alpha.sqrt()*(1-ap)/(1-a)*x
        var=beta*(1-ap)/(1-a);x=mean+(var.clamp_min(0).sqrt()*torch.randn_like(x) if t else 0.)
    return ((x.clamp(-1,1)+1)/2).numpy(),y.numpy()
def run_sampler():
    rows=[]
    for s in SEEDS:
        base=Denoiser();base.load_state_dict(torch.load(ROOT/'models'/f'diffusion_{s}.pt',weights_only=True)['state_dict']);base.eval();teacher=MLP([64,128,64,10]);teacher.load_state_dict(torch.load(ROOT/'models'/f'digits_{s}.pt',weights_only=True)['teacher']);teacher.eval()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');q=torch.ao.quantization.quantize_dynamic(copy.deepcopy(base),{nn.Linear},dtype=torch.qint8)
        for name,m in [('fp32',base),('int8_PTQ_actual',q)]:
            for sampler,fn in [('DDIM40_original',sample),('DDPM100_diagnostic',ddpm)]:
                st=time.perf_counter();gx,gy=fn(m,s+19000);sec=time.perf_counter()-st
                with torch.no_grad():pred=teacher(torch.tensor(gx)).argmax(1).numpy()
                rows.append({'seed':s,'model':name,'sampler':sampler,'class_agreement_proxy':float(np.mean(pred==gy)),'sample_seconds_200':sec,'scope':'exploratory sampler diagnosis, unequal 40 vs 100 evaluation steps; no efficiency comparison claim'})
    save('E6_sampler_audit_raw.json',rows);save('E6_sampler_audit_summary.json',summarize(rows,['model','sampler'],['class_agreement_proxy','sample_seconds_200']))
if __name__=='__main__':
    p=ROOT/'protocol'/'queue_sampler_extension.json'
    if not p.exists():p.write_text(json.dumps({'recorded_utc':datetime.now(timezone.utc).isoformat(),'queue':'two-server FIFO, per-job losses from actual disjoint image test, all timings simulated; no human/factory claim','sampler_audit':'exploratory diagnostic after weak DDIM sample proxy; compare DDPM100 vs DDIM40 using frozen weights, new latent seeds; unequal sampler compute, not primary efficacy evidence'},indent=2))
    run_queue();run_sampler();print('Queue + sampler diagnostic completed')
