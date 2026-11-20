"""Memory-efficient single-tile frozen SigLIP forward. A native checkpoint cross-check precedes use."""
import argparse,json,time,resource,hashlib
from pathlib import Path
from PIL import Image,ImageOps
import numpy as np,torch
from torch.nn import functional as F
from safetensors import safe_open
from split_inference import ROOT,MD,key
def project(x,w,k):
    return F.linear(x,w[k+'.weight'],w.get(k+'.bias'))
def normalize(x,w,k):
    return F.layer_norm(x,(768,),w[k+'.weight'],w[k+'.bias'],1e-6)
def encode(im,w,connector):
    a=np.asarray(im).astype(np.float64);a=(a*(1./255)).astype(np.float32);a=(a-.5)/.5
    p=torch.from_numpy(a).permute(2,0,1)[None].contiguous().to(torch.bfloat16)
    x=F.conv2d(p,w['embeddings.patch_embedding.weight'],w['embeddings.patch_embedding.bias'],stride=16).flatten(2).transpose(1,2)+w['embeddings.position_embedding.weight'][None]
    for j in range(12):
        k='encoder.layers.'+str(j)+'.';z=normalize(x,w,k+'layer_norm1')
        q,kk,v=(project(z,w,k+'self_attn.'+i+'_proj').view(1,1024,12,64).transpose(1,2) for i in ('q','k','v'))
        o=F.scaled_dot_product_attention(q,kk,v,attn_mask=torch.zeros((1,1,1024,1024),dtype=q.dtype),dropout_p=0.,is_causal=False).transpose(1,2).reshape(1,1024,768)
        x=x+project(o,w,k+'self_attn.out_proj')
        z=F.gelu(project(normalize(x,w,k+'layer_norm2'),w,k+'mlp.fc1'),approximate='tanh')
        x=x+project(z,w,k+'mlp.fc2')
    z=normalize(x,w,'post_layernorm').view(1,32,8,3072).permute(0,2,1,3).reshape(1,8,8,12288).permute(0,2,1,3).reshape(1,64,12288)
    return F.linear(z,connector)[0]
def get_image(tag,r):
    if tag=='blank':return Image.new('RGB',(512,512),'white')
    im=Image.open(ROOT/'data'/'images'/(r['page']+'.img')).convert('RGB')
    if tag.startswith('crop-') and r['near']:
        a=np.array([r['boxes'][i] for i in r['near']]);left,top=a[:,:2].min(0);right,bottom=a[:,2:].max(0)
        l=max(0,(left-80)/1000);t=max(0,(top-65)/1000);rr=min(1,(right+80)/1000);b=min(1,(bottom+65)/1000)
        if rr>l and b>t:im=im.crop((l*im.width,t*im.height,rr*im.width,b*im.height))
    return ImageOps.pad(im,(512,512),method=Image.Resampling.LANCZOS,color='white')
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=3);p.add_argument('--verify-only',action='store_true');arg=p.parse_args();torch.set_num_threads(arg.threads);torch.set_num_interop_threads(1)
    plan={};short=[]
    for line in (ROOT/'data'/'inputs.jsonl').open():
        r=json.loads(line);plan.setdefault(r['page'],{'page':r['page']})
        if r['split']=='test':short.append((key('diag'+r['id']),{'page':r['page'],'near':r['near'],'boxes':r['boxes'],'id':r['id']}))
    for _,r in sorted(short)[:64]:plan['crop-'+r['id']]=r
    plan['blank']={};rc=ROOT/'data'/'image_vectors';proof=[];w={}
    with safe_open(MD/'model.safetensors',framework='pt',device='cpu') as h:
        for n in h.keys():
            if n.startswith('model.vision_model.'):w[n.removeprefix('model.vision_model.')]=h.get_tensor(n)
        c=h.get_tensor('model.connector.modality_projection.proj.weight')
    ref_tags=[k for k in plan if (rc/(k+'.pt')).exists()][:2]
    with torch.inference_mode():
        for tag in ref_tags:
            vec=encode(get_image(tag,plan[tag]),w,c);ref=torch.load(rc/(tag+'.pt'),weights_only=True)
            diff=(vec.float()-ref.float());err=diff.norm()/ref.float().norm();proof.append(dict(tag=tag,n=vec.numel(),equal=float((diff==0).float().mean()),relative_l2=float(err),max_abs=float(diff.abs().max())))
        print('reference check',proof,flush=True)
        if len(proof)<2 or max(r['relative_l2'] for r in proof)>1e-6:raise RuntimeError('projection disagrees with original architecture')
        (ROOT/'results'/'vision_path_validation.json').write_text(json.dumps(proof,indent=2))
        if arg.verify_only:return
        with (ROOT/'results'/'doc_image_cache_timing.jsonl').open('a',buffering=1) as out:
            for i,(tag,rr) in enumerate(plan.items()):
                store=rc/(tag+'.pt')
                if store.exists():continue
                t=time.perf_counter();vec=encode(get_image(tag,rr),w,c);tmp=rc/(tag+'.tmp');torch.save(vec.clone(),tmp);tmp.replace(store)
                out.write(json.dumps(dict(tag=tag,kind='crop' if tag.startswith('crop') else 'blank' if tag=='blank' else 'whole',encode_s=time.perf_counter()-t,implementation='torch_low_memory'))+'\n')
                if i%40==0:print('encoded',i+1,'/',len(plan),'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
if __name__=='__main__':main()
