"""Image embeddings from the frozen Idefics3 model, cached by image identity, then its original Llama decoder."""
import argparse,collections,os,gc,json,resource,sys,time,hashlib
from pathlib import Path
from PIL import Image,ImageOps
import torch,numpy as np
ROOT=Path(__file__).resolve().parents[1];INPUT=ROOT.parent/'vera_session'/'inputs';MD=INPUT/'model'
def key(v):return int.from_bytes(hashlib.sha256(v.encode()).digest()[:8],'big')
def base_rows():
    out=[]
    for line in (ROOT/'data'/'inputs.jsonl').open():
        r=json.loads(line)
        out.append({k:r[k] for k in ('id','page','group','split','context','q','near','boxes')})
    return out
def diagonals(rows):return sorted([r for r in rows if r['split']=='test'],key=lambda r:key('diag'+r['id']))[:64]
def cache_tag(r,arm):return 'blank' if arm=='blank' else ('crop-'+r['id'] if arm=='crop' else r['page'])
def visual(rows,limit=0):
    from transformers import AutoProcessor,AutoModelForImageTextToText
    proc=AutoProcessor.from_pretrained(MD,local_files_only=True);proc.image_processor.do_image_splitting=False;proc.image_processor.size={'longest_edge':512}
    m=AutoModelForImageTextToText.from_pretrained(MD,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval();del m.lm_head;del m.model.text_model
    rc=ROOT/'data'/'image_vectors';rc.mkdir(exist_ok=True)
    plan={}
    for r in rows:plan.setdefault(r['page'],(r,'whole'))
    for r in diagonals(rows):plan['crop-'+r['id']]=(r,'crop')
    plan['blank']=(rows[0],'blank')
    times=ROOT/'results'/'doc_image_cache_timing.jsonl'
    with times.open('a',buffering=1) as f,torch.inference_mode():
        for i,(tag,(r,kind)) in enumerate(plan.items()):
            if limit and i>=limit:break
            store=rc/(tag+'.pt')
            if store.exists():continue
            t=time.perf_counter();im=Image.open(ROOT/'data'/'images'/(r['page']+'.img')).convert('RGB')
            if kind=='crop' and r['near']:
                arr=np.array([r['boxes'][j] for j in r['near']],float)
                x0,y0=arr[:,:2].min(0);x1,y1=arr[:,2:].max(0)
                x0=max(0,(x0-80)/1000);x1=min(1,(x1+80)/1000);y0=max(0,(y0-65)/1000);y1=min(1,(y1+65)/1000)
                if x1>x0 and y1>y0:im=im.crop((x0*im.width,y0*im.height,x1*im.width,y1*im.height))
            im=ImageOps.pad(im,(512,512),method=Image.Resampling.LANCZOS,color='white') if kind!='blank' else Image.new('RGB',(512,512),'white')
            b=proc.image_processor(images=[[im]],return_tensors='pt')
            h=m.model.get_image_features(b['pixel_values'].to(torch.bfloat16),b['pixel_attention_mask'])[0];assert h.shape==(64,576),h.shape
            tmp=rc/(tag+'.tmp');torch.save(h.clone(),tmp);tmp.replace(store)
            f.write(json.dumps(dict(tag=tag,kind=kind,encode_s=time.perf_counter()-t))+'\n')
            if i%50==0:print('encoded',i+1,'/',len(plan),'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
def decode(rows,args):
    from transformers import AutoTokenizer,LlamaForCausalLM
    tok=AutoTokenizer.from_pretrained(MD,local_files_only=True);tok.padding_side='left'
    m=LlamaForCausalLM.from_pretrained(ROOT/'data'/'text_model',local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    refs=sorted([r for r in rows if r['split']=='fit'],key=lambda r:key('irrelevant'+r['id']))
    rc=ROOT/'data'/'image_vectors';folder=ROOT/'results';file=folder/args.output
    seen={(r['id'],r['arm']) for r in map(json.loads,file.read_text().splitlines())} if file.exists() else set()
    vec={};special=set(tok.all_special_ids)
    itag='<fake_token_around_image><global-img>'+'<image>'*64+'<fake_token_around_image>'
    def to_prompt(r,arm):
        ctx=r['context'];q=r['q']
        if arm=='copy':ctx=ctx+' '+ctx
        if arm=='irrelevant':ctx=refs[key(r['id'])%len(refs)]['context']
        instr='Question: '+q+' Reply with only the short answer.'
        if arm in ('VO','O','copy','irrelevant'):instr='Document OCR excerpts: '+ctx+'\n'+instr
        # This reproduces the model card chat template exactly for image-first vs text-only messages.
        return ('<|im_start|>User:'+itag if arm!='O' else '<|im_start|>User: ')+instr+'<end_of_utterance>\nAssistant:'
    with file.open('a',buffering=1) as out,torch.inference_mode():
        for arm in args.arms:
            subset=rows if arm in ('V','VO','O') else diagonals(rows)
            if args.split:subset=[r for r in subset if r['split'] in args.split]
            work=sorted([r for r in subset if (r['id'],arm) not in seen],key=lambda r:len(r['context']) if arm in ('O','VO','copy','irrelevant') else len(r['q']))
            if args.priority:
                reps={}
                for entry in rows:
                    g=(entry['split'],entry['group'])
                    if g not in reps or key('rep'+entry['id'])<key('rep'+reps[g]):reps[g]=entry['id']
                repr_ids=set(reps.values());work.sort(key=lambda r:0 if r['split']=='test' else 1 if r['id'] in repr_ids else 2)
            if args.ready_only and arm!='O':work=[r for r in work if (rc/(cache_tag(r,arm)+'.pt')).exists()]
            if args.limit:work=work[:args.limit]
            size=args.batch if arm!='copy' else min(8,args.batch)
            for i in range(0,len(work),size):
                part=work[i:i+size];start=time.perf_counter();cpu_start=time.process_time()
                batch=tok([to_prompt(r,arm) for r in part],padding=True,return_tensors='pt');emb=m.get_input_embeddings()(batch.input_ids)
                if arm!='O':
                    tags=[cache_tag(r,arm) for r in part]
                    for t in tags:
                        if t not in vec:vec[t]=torch.load(rc/(t+'.pt'),weights_only=True)
                    mask=batch.input_ids==49190;assert torch.all(mask.sum(1)==64)
                    emb[mask]=torch.stack([vec[t] for t in tags]).reshape(-1,576)
                pre=time.perf_counter()
                zz=m.generate(input_ids=batch.input_ids,attention_mask=batch.attention_mask,inputs_embeds=emb,max_new_tokens=12,do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=49279,return_dict_in_generate=True,output_scores=True)
                ids=zz.sequences[:,batch.input_ids.shape[1]:]
                pp=torch.stack([v.float().softmax(-1).gather(1,ids[:,t:t+1]).squeeze(1) for t,v in enumerate(zz.scores)],1).numpy()
                duration=time.perf_counter()-start
                for j,r in enumerate(part):
                    seq=ids[j].tolist();leg=[]
                    for t,p in zip(seq,pp[j]):
                        if t in special:break
                        leg.append(p)
                    out.write(json.dumps(dict(id=r['id'],arm=arm,answer=tok.decode(seq,skip_special_tokens=True).strip(),confidence=float(np.exp(np.log(np.clip(leg,1e-8,1)).mean())) if leg else 0.,tokens=len(leg),batch_s=duration,batch_n=len(part),preprocess_s=pre-start,batch_id=arm+'-'+part[0]['id'],rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,cache_misses=0,batch_cpu_s=time.process_time()-cpu_start),ensure_ascii=False)+'\n')
                if i%(size*5)==0:print(arm,i+len(part),'/',len(work),'batch_s',round(duration,2),'rss',int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),flush=True)
            print('done',arm,len(work),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['vision','decode']);a.add_argument('--batch',type=int,default=12);a.add_argument('--ready-only',action='store_true');a.add_argument('--split',nargs='+');a.add_argument('--limit',type=int,default=0);a.add_argument('--priority',action='store_true');a.add_argument('--output',default='doc_generations.jsonl');a.add_argument('--threads',type=int,default=2);a.add_argument('--arms',nargs='+',default=['V','VO','O','copy','irrelevant','crop','blank']);args=a.parse_args()
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    data=base_rows();
    if args.stage=='decode':
        for r in data:r.pop('near',None);r.pop('boxes',None)
    print('starting',args.stage,len(data),flush=True);visual(data,args.limit) if args.stage=='vision' else decode(data,args)
