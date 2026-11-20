"""Exploratory paired resolution control. Four genuinely detailed tiles vs four repeated global views."""
import argparse,collections,csv,hashlib,json,time
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageOps
from split_inference import ROOT,MD,key
def sample(size=32):
    vals=[r for r in map(json.loads,(ROOT/'results'/'doc_manifest.jsonl').open()) if r['split']=='test'];data={r['id']:(r['q'],r['context']) for r in map(json.loads,(ROOT/'data'/'inputs.jsonl').open())};rr=sorted(vals,key=lambda r:key('diag'+r['id']))[:size]
    return [{**r,'q':data[r['id']][0],'context':data[r['id']][1]} for r in rr]
def enc(rr):
    from safetensors import safe_open
    from vision_low_memory import encode
    rc=ROOT/'data'/'detail_tiles';rc.mkdir(exist_ok=True);w={}
    with safe_open(MD/'model.safetensors',framework='pt',device='cpu') as f:
        for n in f.keys():
            if n.startswith('model.vision_model.'):w[n.removeprefix('model.vision_model.')]=f.get_tensor(n)
        c=f.get_tensor('model.connector.modality_projection.proj.weight')
    with (ROOT/'results'/'doc_detail_encode.jsonl').open('a',buffering=1) as out,torch.inference_mode():
        for page in dict.fromkeys(r['page'] for r in rr):
            large=ImageOps.pad(Image.open(ROOT/'data'/'images'/(page+'.img')).convert('RGB'),(1024,1024),method=Image.Resampling.LANCZOS,color='white')
            for i in range(4):
                pp=rc/(page+'-'+str(i)+'.pt')
                if pp.exists():continue
                t=time.perf_counter();xx=i%2*512;yy=i//2*512;v=encode(large.crop((xx,yy,xx+512,yy+512)),w,c);tmp=pp.with_suffix('.tmp');torch.save(v.clone(),tmp);tmp.replace(pp)
                out.write(json.dumps(dict(page=page,tile=i,seconds=time.perf_counter()-t))+'\n')
def dec(rr,with_ocr=False):
    from transformers import AutoTokenizer,LlamaForCausalLM
    tok=AutoTokenizer.from_pretrained(MD,local_files_only=True);tok.padding_side='left';m=LlamaForCausalLM.from_pretrained(ROOT/'data'/'text_model',local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    rc=ROOT/'data'/'detail_tiles';gl=ROOT/'data'/'image_vectors';src=ROOT/'results'/('doc_detail_ocr_predictions.jsonl' if with_ocr else 'doc_detail_predictions.jsonl')
    seen={(r['arm'],r['id']) for r in map(json.loads,src.open())} if src.exists() else set()
    fake='<fake_token_around_image>';img='<image>'*64;tag=''.join(''.join(fake+f'<row_{i+1}_col_{j+1}>'+img for j in range(2))+'\n' for i in range(2))+'\n'+fake+'<global-img>'+img+fake
    with src.open('a',buffering=1) as out,torch.inference_mode():
        for visual in ['global_repeated_5','detail_2x2_global']:
            arm=visual+'_ocr' if with_ocr else visual
            rem=[r for r in rr if (arm,r['id']) not in seen]
            for i in range(0,len(rem),2):
                part=rem[i:i+2];t=time.perf_counter();txt=['<|im_start|>User:'+tag+('Document OCR excerpts: '+r['context']+'\n' if with_ocr else '')+'Question: '+r['q']+' Reply with only the short answer.<end_of_utterance>\nAssistant:' for r in part]
                inp=tok(txt,padding=True,return_tensors='pt');e=m.get_input_embeddings()(inp.input_ids);vec=[]
                for r in part:
                    glob=torch.load(gl/(r['page']+'.pt'),weights_only=True)
                    local=[glob]*4 if visual=='global_repeated_5' else [torch.load(rc/(r['page']+'-'+str(j)+'.pt'),weights_only=True) for j in range(4)]
                    vec.extend(local+[glob])
                mask=inp.input_ids==49190;assert torch.all(mask.sum(1)==320);e[mask]=torch.stack(vec).reshape(-1,576)
                ans=m.generate(input_ids=inp.input_ids,attention_mask=inp.attention_mask,inputs_embeds=e,max_new_tokens=12,do_sample=False,eos_token_id=49279,pad_token_id=tok.pad_token_id);strs=tok.batch_decode(ans[:,inp.input_ids.shape[1]:],skip_special_tokens=True);duration=time.perf_counter()-t
                for r,text in zip(part,strs):out.write(json.dumps(dict(arm=arm,id=r['id'],group=r['group'],answer=text.strip(),batch_s=duration,batch_n=len(part)),ensure_ascii=False)+'\n')
                if i%8==0:print(arm,i+len(part),flush=True)
def score(rr,name='doc_detail_pairs.csv'):
    from doc_score import scores,interval
    raw=ROOT/'results';pred={(r['arm'],r['id']):r['answer'] for f in ('doc_detail_predictions.jsonl','doc_generations.jsonl') for r in map(json.loads,(raw/f).open())};gold=json.loads((ROOT/'data'/'gold.json').read_text());groups=np.array([r['group'] for r in rr]);out=[]
    for a,b in [('V','global_repeated_5'),('V','detail_2x2_global'),('global_repeated_5','detail_2x2_global'),('detail_2x2_global','VO')]:
        x=np.asarray([scores(pred[a,r['id']],gold[r['id']]) for r in rr]);y=np.asarray([scores(pred[b,r['id']],gold[r['id']]) for r in rr]);d=y[:,0]-x[:,0];lo,hi=interval(d,groups);out.append(dict(base=a,target=b,n=len(rr),groups=len(set(groups)),base_correct=int(x[:,0].sum()),new_correct=int(y[:,0].sum()),repair=int((d>0).sum()),harm=int((d<0).sum()),delta=d.mean(),lo=lo,hi=hi,anls_delta=(y[:,1]-x[:,1]).mean()))
    with (raw/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['encode','decode','score','decode_ocr']);ap.add_argument('--size',type=int,choices=[32,200],default=32);a=ap.parse_args()
    torch.set_num_threads(1 if a.stage!='encode' else 3);torch.set_num_interop_threads(1);rr=sample(a.size)
    if a.stage=='score' and a.size==200:
        score(rr[:32]);score(rr[32:],'doc_detail_holdout_pairs.csv');score(rr,'doc_detail_full_pairs.csv')
        seed_groups={r['group'] for r in rr[:32]}
        fresh=[r for r in rr[32:] if r['group'] not in seed_groups];score(fresh,'doc_detail_new_source_pairs.csv')
    elif a.stage=='decode_ocr':dec(rr,with_ocr=True)
    else:{'encode':enc,'decode':dec,'score':score}[a.stage](rr)
