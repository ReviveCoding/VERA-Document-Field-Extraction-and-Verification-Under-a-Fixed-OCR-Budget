"""Frozen Llama decoder with KV cache and the original Rust tokenizer. No hidden-answer access."""
import argparse,hashlib,json,time,resource,os
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from split_inference import ROOT,MD,key,cache_tag
def rms(z,w):
    f=z.float();return w*(f*torch.rsqrt(f.square().mean(-1,keepdim=True)+1e-5)).to(z.dtype)
def rotate(x):
    a,b=x.chunk(2,dim=-1);return torch.cat((-b,a),-1)
class Text:
    def __init__(self,precision='bf16'):
        self.precision=precision
        self.tok=Tokenizer.from_file(str(MD/'tokenizer.json'))
        self.special={v['id'] for v in json.loads((MD/'tokenizer.json').read_text())['added_tokens'] if v['special']}
        with safe_open(MD/'model.safetensors',framework='pt',device='cpu') as f:
            self.out=f.get_tensor('lm_head.weight');self.embed=f.get_tensor('model.text_model.embed_tokens.weight');self.norm=f.get_tensor('model.text_model.norm.weight');self.layers=[]
            for i in range(30):
                def get(k):return f.get_tensor('model.text_model.layers.'+str(i)+'.'+k+'.weight')
                self.layers.append((get('input_layernorm'),torch.cat([get('self_attn.'+n+'_proj') for n in ['q','k','v']]),get('self_attn.o_proj'),get('post_attention_layernorm'),torch.cat([get('mlp.gate_proj'),get('mlp.up_proj')]),get('mlp.down_proj')))
        if precision=='int8':
            def pack(w):
                s=w.float().abs().amax(1).clamp_min(1e-7)/127
                q=torch.quantize_per_channel(w.float(),s,torch.zeros(len(s),dtype=torch.int64),0,torch.qint8)
                return torch.ops.quantized.linear_prepack(q,None)
            self.out=pack(self.out)
            for i,(a,b,c,d,e,f) in enumerate(self.layers):self.layers[i]=(a,pack(b),pack(c),d,pack(e),pack(f))
        self.freq=1./(100000**(torch.arange(0,64,2,dtype=torch.float32)/64))
    def linear(self,x,w):
        if self.precision=='int8':return torch.ops.quantized.linear_dynamic(x.float(),w,reduce_range=True).to(torch.bfloat16)
        return F.linear(x,w)
    def batch(self,text,visual=None):
        allids=[e.ids for e in self.tok.encode_batch(text,add_special_tokens=True)];l=max(map(len,allids))
        ids=torch.tensor([[2]*(l-len(v))+v for v in allids]);mask=torch.tensor([[False]*(l-len(v))+[True]*len(v) for v in allids]);z=F.embedding(ids,self.embed)
        if visual is not None:
            maskimg=ids==49190;assert (maskimg.sum(1)==64).all();z[maskimg]=torch.stack(visual).reshape(-1,576)
        return z,mask
    def forward(self,z,mask,past):
        b,l,_=z.shape;pos=mask.long().cumsum(1)-1;pos.masked_fill_(~mask,1);pos=pos[:,-l:]
        angle=pos.float().unsqueeze(-1)*self.freq;angle=torch.cat((angle,angle),-1);co=angle.cos().to(z.dtype)[:,None];si=angle.sin().to(z.dtype)[:,None];L=mask.shape[1]
        allow=mask[:,None,None,:]
        if l>1:allow=allow&(torch.arange(L)[None,None,None,:]<=torch.arange(L-l,L)[None,None,:,None])
        cache=[]
        for i,(n1,qkv,op,n2,gu,down) in enumerate(self.layers):
            q,k,v=self.linear(rms(z,n1),qkv).split((576,192,192),-1)
            q=q.reshape(b,l,9,64).transpose(1,2);k=k.reshape(b,l,3,64).transpose(1,2);v=v.reshape(b,l,3,64).transpose(1,2)
            q=q*co+rotate(q)*si;k=k*co+rotate(k)*si
            if past is not None:k=torch.cat((past[i][0],k),2);v=torch.cat((past[i][1],v),2)
            cache.append((k,v));kk=k.repeat_interleave(3,1);vv=v.repeat_interleave(3,1)
            att=F.scaled_dot_product_attention(q,kk,vv,attn_mask=allow,dropout_p=0.).transpose(1,2).reshape(b,l,576)
            z=z+self.linear(att,op);gate,up=self.linear(rms(z,n2),gu).chunk(2,dim=-1);z=z+self.linear(F.silu(gate)*up,down)
        return rms(z[:,-1],self.norm),cache
    def generate(self,text,visual):
        z,mask=self.batch(text,visual);past=None;b=len(text);ended=torch.zeros(b,dtype=torch.bool);seq=[];pps=[]
        for _ in range(12):
            h,past=self.forward(z,mask,past);logits=self.linear(h,self.out).float();choose=logits.argmax(1);p=logits.softmax(-1).gather(1,choose[:,None]).squeeze(1)
            choose=torch.where(ended,2,choose);seq.append(choose.tolist());pps.append(p.tolist());ended|=choose==49279
            if ended.all():break
            z=F.embedding(choose,self.embed)[:,None,:];mask=torch.cat((mask,torch.ones(b,1,dtype=torch.bool)),1)
        result=[]
        for ids,pr in zip(zip(*seq),zip(*pps)):
            leg=[]
            for tok,p in zip(ids,pr):
                if tok in self.special:break
                leg.append(p)
            result.append((self.tok.decode(list(ids),skip_special_tokens=True).strip(),float(np.exp(np.log(np.clip(leg,1e-8,1)).mean())) if leg else 0.,len(leg)))
        return result
def data():
    rows=[]
    for l in (ROOT/'data'/'inputs.jsonl').open():
        r=json.loads(l);rows.append({k:r[k] for k in ('id','page','group','split','q','context')})
    return rows
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch',type=int,default=12);ap.add_argument('--threads',type=int,default=3);ap.add_argument('--arms',nargs='+',default=['O','V','VO','copy','irrelevant','crop','blank']);ap.add_argument('--precision',choices=['bf16','int8'],default='bf16');ap.add_argument('--verify',action='store_true');ap.add_argument('--ready-only',action='store_true');args=ap.parse_args()
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);rows=data();md=Text(args.precision);folder=ROOT/'results';rc=ROOT/'data'/'image_vectors';vec={};refs=sorted([r for r in rows if r['split']=='fit'],key=lambda r:key('irrelevant'+r['id']))
    native={}
    for f in ['doc_uncached_timing.jsonl','doc_native_O_validation.jsonl']:
        if (folder/f).exists():
            for r in map(json.loads,(folder/f).read_text().splitlines()):native[r['arm'],r['id']]=r
    file=folder/(('int8_check.jsonl' if args.verify else 'doc_int8.jsonl') if args.precision=='int8' else ('lightweight_text_check.jsonl' if args.verify else 'doc_generations.jsonl'));seen={(r['arm'],r['id']) for r in map(json.loads,file.read_text().splitlines())} if file.exists() else set()
    itag='<fake_token_around_image><global-img>'+'<image>'*64+'<fake_token_around_image>'
    def prompt(r,arm):
        ctx=r['context']
        if arm=='copy':ctx=ctx+' '+ctx
        if arm=='irrelevant':ctx=refs[key(r['id'])%len(refs)]['context']
        instr='Question: '+r['q']+' Reply with only the short answer.'
        if arm in ('VO','O','copy','irrelevant'):instr='Document OCR excerpts: '+ctx+'\n'+instr
        return ('<|im_start|>User:'+itag if arm!='O' else '<|im_start|>User: ')+instr+'<end_of_utterance>\nAssistant:'
    with file.open('a',buffering=1) as out,torch.inference_mode():
        for arm in args.arms:
            subset=rows if arm in ('O','VO','V') else sorted([r for r in rows if r['split']=='test'],key=lambda r:key('diag'+r['id']))[:64]
            work=sorted([r for r in subset if (arm,r['id']) not in seen],key=lambda r:len(r['context']) if arm in ('O','VO','copy','irrelevant') else len(r['q']))
            if args.verify:work=[r for r in work if (arm,r['id']) in native and (arm=='O' or (rc/(cache_tag(r,arm)+'.pt')).exists())][:12]
            if args.ready_only and arm!='O':work=[r for r in work if (rc/(cache_tag(r,arm)+'.pt')).exists()]
            size=args.batch if arm!='copy' else min(8,args.batch)
            for i in range(0,len(work),size):
                part=work[i:i+size];t=time.perf_counter();visual=None
                if arm!='O':
                    tags=[cache_tag(r,arm) for r in part]
                    for tag in tags:
                        if tag not in vec:vec[tag]=torch.load(rc/(tag+'.pt'),weights_only=True)
                    visual=[vec[tag] for tag in tags]
                texts=[prompt(r,arm) for r in part];pre=time.perf_counter();answers=md.generate(texts,visual);dt=time.perf_counter()-t
                for r,(answer,conf,m) in zip(part,answers):
                    rec=dict(id=r['id'],arm=arm,answer=answer,confidence=conf,tokens=m,batch_s=dt,batch_n=len(part),preprocess_s=pre-t,batch_id=arm+'-'+part[0]['id'],rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,cache_misses=0)
                    if args.verify:rec['native']=native[arm,r['id']]['answer']
                    out.write(json.dumps(rec,ensure_ascii=False)+'\n')
                if i%(5*size)==0:print(arm,i+len(part),'/',len(work),'seconds',round(dt,2),'rss',int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),flush=True)
            print('complete arm',arm,len(work),flush=True)
if __name__=='__main__':main()
