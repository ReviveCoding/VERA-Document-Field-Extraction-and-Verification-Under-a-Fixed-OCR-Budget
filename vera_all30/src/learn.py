from featurize import *
import torch
from torch import nn
from torch.nn import functional as F
SEED=31
def tensor(x):return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32)
def labels(row,q,page):
    b=row['box'];sc=np.array([page['w'],page['h']]*2);gt=np.array(q['truth'])/sc;own=intersect(b,gt);coverage=own/mass(gt);purity=own/mass(b);iou=own/(mass(b)+mass(gt)-own+1e-7)
    y=.65*iou+.35*arr([plain(t)==plain(q['answer']) for t in row['text']])
    others=[np.array(e['box'])/sc for e in page['form'] if e['label']=='answer' and e['id']!=q['aid'] and e['text'].strip()]
    if others:
        other=arr(others);inter=intersect(b[:,None,:],other);o=other[inter.argmax(1)];mix=inter.max(1)/mass(b)
    else:o=np.zeros_like(b);mix=np.zeros(len(b))
    win=row['windows'];seen=intersect(win,gt)/mass(gt)
    foreign=intersect(win,o[:,None,:])/mass(win)
    readable=float(q.get('fit_readable',1.))
    state=np.stack([seen,np.maximum.accumulate(seen,1),np.clip(foreign,0,1),readable*np.broadcast_to(purity[:,None],seen.shape)*(1-np.clip(foreign,0,1))],-1)
    scales=np.c_[np.maximum(b[:,2]-b[:,0],.06),np.maximum(b[:,3]-b[:,1],.025)];scales=np.tile(scales,(1,2));offset=np.clip((gt-b)/scales,-3,3)
    return y,arr(state),arr(offset),arr((o-b)/scales),arr(iou),arr(scales)
class Ranker(nn.Module):
    def __init__(self,d,t,kind):
        super().__init__();self.kind=kind;self.proj=nn.Sequential(nn.Linear(d,40),nn.LayerNorm(40),nn.SiLU())
        self.cell=nn.LSTMCell(t,24) if kind in ('lstm','pht') else None
        self.static=nn.Linear(t,24);self.state=nn.Linear(24,4);self.gate=nn.Linear(t+4,1);self.out=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,x,seq):
        if self.cell is None:h=torch.tanh(self.static(seq.mean(1)));s=None
        else:
            h=seq.new_zeros(len(seq),24);c=torch.zeros_like(h);ss=[]
            for t in range(seq.shape[1]):
                z=seq[:,t];hh,cc=self.cell(z,(h,c))
                if self.kind=='pht':
                    alpha=torch.sigmoid(self.gate(torch.cat([z,torch.sigmoid(self.state(hh))],1)))
                    if t:alpha=alpha*(z!=seq[:,t-1]).any(1,keepdim=True)
                    h=h+alpha*(hh-h);c=c+alpha*(cc-c)
                else:h,c=hh,cc
                ss.append(self.state(h))
            s=torch.stack(ss,1)
        return self.out(torch.cat([self.proj(x),h],1)).squeeze(-1),s
def train_rank(rows,truth,pg,obs,typ,kind,seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    xs=[];ss=[];ys=[];st=[];edit=[];index={}
    for row in rows:
        y,state,*_=labels(row,truth[row['id']],pg[row['page']])
        chosen=sorted(set(list(np.argsort(-y)[:5])+list(range(min(3,len(y))))+rng.choice(len(y),min(8,len(y)),replace=False).tolist()+[v['idx'] for v in obs.get(row['id'],[])]))
        for j in chosen:index[(row['id'],j)]=len(xs);xs.append(row['feat'][j]);ss.append(row['seq'][j]);ys.append(y[j]);st.append(state[j])
        for v in obs.get(row['id'],[]):
            if typ==6 or (typ==7 and not v['target']) or (typ==9 and not(v['readable'] and v['orig'])):continue
            edit.append((index[row['id'],v['idx']],v['target'],v['copy'],v['sens'],v['fp']))
    x,s,y,states=map(lambda a:tensor(np.array(a)),(xs,ss,ys,st));ed=np.array(edit);model=Ranker(x.shape[1],s.shape[2],kind);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.003)
    for ep in range(14):
        for idx in torch.randperm(len(x)).split(192):
            z,aux=model(x[idx],s[idx]);loss=(F.binary_cross_entropy_with_logits(z,y[idx],reduction='none')*(1+2*y[idx])).mean()
            if kind=='pht':loss+=.4*F.binary_cross_entropy_with_logits(aux,states[idx].clamp(0,1))
            if len(ed):
                sample=ed[rng.integers(0,len(ed),min(56,len(ed)))];j=sample[:,0].astype(int)
                log,_=model(x[j],s[j]);pr=log.sigmoid();target=tensor(sample[:,1]);orig=tensor(sample[:,2]);pr=target*pr+(1-target)*(1-pr)
                if typ==10:pr=(tensor(sample[:,4])+(tensor(sample[:,3])-tensor(sample[:,4]))*pr)
                loss+=.16*F.binary_cross_entropy(pr.clamp(1e-5,1-1e-5),orig)
            opt.zero_grad();loss.backward();opt.step()
    return model.eval()
class Geometry(nn.Module):
    def __init__(self,d):
        super().__init__();self.fn=nn.Sequential(nn.Linear(d,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,4))
    def forward(self,x):return self.fn(x)
SIGN=torch.tensor([-1,-1,1,1],dtype=torch.float32)
def geo_train(rows,truth,pg):
    xx=[];yy=[];oo=[];wh=[]
    for r in rows:
        _,_,off,other,iou,scale=labels(r,truth[r['id']],pg[r['page']]);idx=np.flatnonzero(iou>.08)
        xx.extend(r['feat'][idx]);yy.extend(off[idx]);oo.extend(other[idx]);wh.extend((r['box'][idx,2:]-r['box'][idx,:2])/scale[idx,:2])
    x,y,o,wh=map(lambda a:tensor(np.asarray(a)),(xx,yy,oo,wh));torch.manual_seed(31);direct,expand,residual=Geometry(x.shape[-1]),Geometry(x.shape[-1]),Geometry(x.shape[-1]+4)
    for kind,net in [('direct',direct),('expand',expand),('residual',residual)]:
        opt=torch.optim.AdamW(net.parameters(),lr=.0015)
        for ep in range(38):
            for ids in torch.randperm(len(x)).split(96):
                xx,yy=x[ids],y[ids]
                if kind=='direct':loss=F.smooth_l1_loss(net(xx),yy,beta=.15)
                elif kind=='expand':
                    e=F.softplus(net(xx));err=(yy*SIGN).clamp_min(0)-e;loss=torch.maximum(.82*err,-.18*err).mean()
                else:
                    e=F.softplus(expand(xx)).detach();final=SIGN*e+torch.tanh(net(torch.cat([xx,e],1)))*2
                    loss=F.smooth_l1_loss(final,yy,beta=.15)
                    norm=torch.cat([torch.zeros_like(wh[ids]),wh[ids]],1);pred=norm+final;gold=norm+yy;oth=norm+o[ids]
                    def ar(b):return (b[:,2:]-b[:,:2]).clamp_min(0).prod(1)
                    def ov(a,b):return (torch.minimum(a[:,2:],b[:,2:])-torch.maximum(a[:,:2],b[:,:2])).clamp_min(0).prod(1)
                    loss+=.07*((1-ov(pred,gold)/(ar(gold)+1e-5)).mean())+.04*(ov(pred,oth)/(ar(pred)+1e-5)).mean()
                opt.zero_grad();loss.backward();opt.step()
    return direct.eval(),expand.eval(),residual.eval()
def scalar(v):return float(v.detach()) if torch.is_tensor(v) else float(v)
def action(row,j,score,b=None,right=False):
    return dict(box=row['box'][j].tolist() if b is None else np.asarray(b).tolist(),right=right,base=row['text'][j],score=float(score),index=int(j))
def main():
    torch.set_num_threads(1)
    man=jread(RES/'funsd_manifest.json')
    if (RES/'external_manifest.json').exists() and '--fit-only' not in sys.argv:man+=jread(RES/'external_manifest.json')
    truth={q['id']:q for q in man}
    if '--fit-only' in sys.argv:man=[q for q in man if q['split']=='fit']
    rows=allrows(man);fit=[r for r in rows if r['split']=='fit'];pg={p:readpage(p) for p in {r['page'] for r in fit}}
    if (RES/'fit_readability.json').exists():
        for i,v in jread(RES/'fit_readability.json').items():truth[i]['fit_readable']=v['exact']
    ed=defaultdict(list)
    for v in jread(RES/'edit_observations.json'):ed[v['id']].append(v)
    networks={}
    for typ in (6,7,8,9,10,16,17,18):
        kind={17:'lstm',18:'pht'}.get(typ,'static');dest=RES/('rank_'+str(typ)+'.pt')
        if dest.exists():
            networks[typ]=Ranker(fit[0]['feat'].shape[1],fit[0]['seq'].shape[2],kind).eval()
            networks[typ].load_state_dict(torch.load(dest,weights_only=True))
        else:
            if typ==18 and not (RES/'fit_readability.json').exists():raise RuntimeError('training OCR labels required for PHT')
            networks[typ]=train_rank(fit,truth,pg,ed,typ if typ in range(6,11) else 6,kind,SEED)
            torch.save(networks[typ].state_dict(),str(dest)+'.part');Path(str(dest)+'.part').replace(dest);print('trained',typ,flush=True)
    gp=RES/'geometry.pt'
    if gp.exists():
        d=fit[0]['feat'].shape[1];geo=[Geometry(n).eval() for n in [d,d,d+4]]
        for m,sd in zip(geo,torch.load(gp,weights_only=True)):m.load_state_dict(sd)
    else:
        geo=geo_train(fit,truth,pg);torch.save([v.state_dict() for v in geo],str(gp)+'.part');Path(str(gp)+'.part').replace(gp)
    if '--fit-only' in sys.argv:return
    data=[];timing=defaultdict(float)
    with torch.inference_mode():
        for r in rows:
            if r['split']=='fit':continue
            x=tensor(r['feat']);s=tensor(r['seq']);actions={'01':action(r,0,x[0,0]),'02':action(r,0,x[0,0],right=True)}
            for typ in list(networks)+[19,20]:
                net=networks.get(typ,networks[18]);seq=s
                if typ==19:seq=s[:,[3,0,6,1,5,2,7,4]]
                if typ==20:seq=s.repeat_interleave(2,dim=1)
                tic=time.perf_counter();log,_=net(x,seq);j=int(log.argmax());score=scalar(log[j].sigmoid());timing[str(typ)]+=time.perf_counter()-tic
                actions[str(typ).zfill(2)]=action(r,j,score,right=True)
            jstar=actions['10']['index'];actions['14']=action(r,jstar,actions['10']['score'])
            for typ,j in [(11,0),(12,0),(13,0),(15,jstar)]:
                bx=r['box'][j];sc=np.tile(np.maximum(bx[2:]-bx[:2],[.06,.025]),2);xx=x[j:j+1];e=F.softplus(geo[1](xx))
                if typ==11:off=geo[0](xx)
                elif typ==12:off=SIGN*e
                else:off=SIGN*e+torch.tanh(geo[2](torch.cat([xx,e],1)))*2
                final=clipbox(bx+np.clip(off[0].numpy(),-3,3)*sc)
                actions[str(typ)]=action(r,j,actions['10']['score'] if typ==15 else x[0,0],final)
            data.append(dict(id=r['id'],page=r['page'],split=r['split'],actions=actions))
    jwrite(CACHE/'actions.json.gz',data);jwrite(RES/'rank_seconds.json',timing);print('actions',len(data),flush=True)
if __name__=='__main__':main()
