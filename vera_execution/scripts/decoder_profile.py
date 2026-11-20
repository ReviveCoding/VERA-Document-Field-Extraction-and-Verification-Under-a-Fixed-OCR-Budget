"""Paired CPU shape comparison on fixed development prompts, used only to select execution settings."""
import json,time,csv,resource
from pathlib import Path
import torch
from transformers import AutoTokenizer,LlamaForCausalLM
from split_inference import ROOT,MD,key
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    data=[]
    for line in (ROOT/'data'/'inputs.jsonl').open():
        r=json.loads(line)
        if r['split']=='dev':data.append({k:r[k] for k in ('id','q','context','page')})
    sample=sorted(data,key=lambda r:key('cpu-shape'+r['id']))[:8]
    t=AutoTokenizer.from_pretrained(MD,local_files_only=True);t.padding_side='left'
    m=LlamaForCausalLM.from_pretrained(ROOT/'data'/'text_model',local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval();rc=ROOT/'data'/'image_vectors'
    v={r['page']:torch.load(rc/(r['page']+'.pt'),weights_only=True) for r in sample}
    tag='<fake_token_around_image><global-img>'+'<image>'*64+'<fake_token_around_image>'
    def run(rows,arm,batch):
        start=time.perf_counter();cpu=time.process_time();ans=[]
        with torch.inference_mode():
            for offset in range(0,len(rows),batch):
                rr=rows[offset:offset+batch];txt=['<|im_start|>User:'+tag+('Document OCR excerpts: '+r['context']+'\n' if arm=='VO' else '')+'Question: '+r['q']+' Reply with only the short answer.<end_of_utterance>\nAssistant:' for r in rr]
                inp=t(txt,padding=True,return_tensors='pt');b=m.get_input_embeddings()(inp.input_ids);b[inp.input_ids==49190]=torch.stack([v[r['page']] for r in rr]).reshape(-1,576)
                out=m.generate(input_ids=inp.input_ids,attention_mask=inp.attention_mask,inputs_embeds=b,max_new_tokens=12,do_sample=False,eos_token_id=49279,pad_token_id=t.pad_token_id,return_dict_in_generate=True,output_scores=True)
                ans+=t.batch_decode(out.sequences[:,inp.input_ids.shape[1]:],skip_special_tokens=True)
        return time.perf_counter()-start,time.process_time()-cpu,ans
    records=[];fixed={}
    for nt,bs in [(1,4),(1,8),(3,8),(2,4),(4,8)]:
        torch.set_num_threads(nt)
        for arm in ['V','VO']:
            elapsed,cpu,ans=run(sample,arm,bs)
            if arm not in fixed:fixed[arm]=ans
            row=dict(threads=nt,batch=bs,arm=arm,n=len(sample),wall_s=elapsed,cpu_s=cpu,agree_with_first=sum(x==y for x,y in zip(fixed[arm],ans)),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024);records.append(row);print(row,flush=True)
            with (ROOT/'results'/'doc_decoder_profile.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(records)
if __name__=='__main__':main()
