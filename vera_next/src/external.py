"""Rebuild real held-out FUNSD form questions, independent page OCR and source overlap diagnostics."""
from pathlib import Path
import csv,hashlib,io,json,os,re,subprocess,sys,time,zipfile
import numpy as np
from PIL import Image,ImageOps
HERE=Path(__file__).resolve().parents[1];BASE=Path(os.getenv('VERA_BASE',HERE.parent/'vera_execution'));sys.path.insert(0,str(BASE/'scripts'))
from doc_inputs import key,retrieve
OUT=HERE/'external'
for p in ['data/images','data/detail_tiles','data/image_vectors','results']:(OUT/p).mkdir(parents=True,exist_ok=True)
dest=OUT/'data/text_model'
if not dest.exists():dest.symlink_to((BASE/'data/text_model').resolve())
def save(path,rows):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
def fingerprint(im):
    v=np.asarray(ImageOps.fit(im.convert('L'),(9,8)),dtype=int)
    return int.from_bytes(np.packbits(v[:,1:]>v[:,:-1]).tobytes(),'big')
def prepare():
    z=zipfile.ZipFile(HERE/'base/funsd.zip')
    members=sorted(n for n in z.namelist() if n.startswith('dataset/testing_data/annotations/') and n.endswith('.json'))
    inputs=[];annot=[];refs={};boxrefs={};timings=[];manifest=[]
    def marks(f):
        return [fingerprint(Image.open(f)),hashlib.sha256(f.read_bytes()).hexdigest()]
    known=[(p.stem,*marks(p)) for p in (BASE/'data/images').glob('*.img')]
    prior=[]
    for f in members:
        page=Path(f).stem;b=z.read('dataset/testing_data/images/'+page+'.png')
        original=json.loads(z.read(f))['form'];ents={e['id']:e for e in original}
        pairs={}
        for e in original:
            for a,c in e['linking']:
                if a not in ents or c not in ents:continue
                if ents[a]['label']=='answer' and ents[c]['label']=='question':a,c=c,a
                if ents[a]['label']=='question' and ents[c]['label']=='answer':pairs.setdefault(a,set()).add(c)
        valid=[(a,next(iter(c))) for a,c in pairs.items() if len(c)==1 and ents[a]['text'].strip() and all(ents[s]['text'].strip() for s in c)]
        chosen=sorted(valid,key=lambda t:key('vera-external-field/'+page+'/'+str(t[0])))[:2]
        p=OUT/'data/images'/(page+'.img');p.write_bytes(b);im=Image.open(p);w,h=im.size
        fp=fingerprint(im);sha=hashlib.sha256(b).hexdigest()
        manifest.append(dict(page=page,unique_links=len(valid),selected=len(chosen),sha256=sha,exact_original=int(any(x[2]==sha for x in known)),min_dhash_original=min((fp^x[1]).bit_count() for x in known),min_dhash_prior_external=min([(fp^v).bit_count() for v in prior]+[64])));prior.append(fp)
        if not chosen:continue
        t=time.perf_counter()
        raw=subprocess.check_output(['tesseract',str(p),'stdout','-l','eng','--psm','3','tsv'],stderr=subprocess.DEVNULL,env={**os.environ,'OMP_THREAD_LIMIT':'1'})
        d=list(csv.DictReader(io.StringIO(raw.decode()),delimiter='\t',quoting=csv.QUOTE_NONE));ocr=[];boxes=[]
        norm=lambda bb:[round(1000*bb[0]/w,2),round(1000*bb[1]/h,2),round(1000*bb[2]/w,2),round(1000*bb[3]/h,2)]
        for line in d:
            s=(line['text'] or '').strip()
            if line['level']!='5' or not s:continue
            x,y,dw,dh=[int(line[k]) for k in ['left','top','width','height']]
            ocr.append(s);boxes.append(norm([x,y,x+dw,y+dh]))
        timings.append(dict(page=page,seconds=time.perf_counter()-t,words=len(ocr)))
        clean=[(word['text'],norm(word['box'])) for e in sorted(original,key=lambda e:(round(e['box'][1]/8),e['box'][0])) for word in e['words'] if word['text'].strip()]
        for a,c in chosen:
            i=page+'-q'+str(a);q='What is the value of the field "'+ents[a]['text'].strip().rstrip(':')+'"?'
            base=dict(id=i,page=page,group=page,split='external',q=q)
            for words,bb,rows in [(ocr,boxes,inputs),([v[0] for v in clean],[v[1] for v in clean],annot)]:
                context,near,over=retrieve(q,words,bb);rows.append(dict(**base,ocr=words,boxes=bb,context=context,near=near,overlap=over))
            refs[i]=[ents[c]['text'].strip()];boxrefs[i]=[v/1000 for v in norm(ents[c]['box'])]
    save(OUT/'inputs.jsonl',inputs);save(OUT/'annotated_inputs.jsonl',annot)
    (OUT/'gold.json').write_text(json.dumps(refs));(OUT/'boxes.json').write_text(json.dumps(boxrefs))
    save(HERE/'results/external_ocr_timing.jsonl',timings);save(HERE/'results/external_manifest.jsonl',manifest)
    print('external',len(inputs),len(timings),len(manifest),flush=True)
def global_vectors():
    import torch
    from safetensors import safe_open
    from split_inference import MD
    from vision_low_memory import encode
    torch.set_num_threads(2);torch.set_num_interop_threads(1);w={}
    with safe_open(MD/'model.safetensors',framework='pt',device='cpu') as f:
        for n in f.keys():
            if n.startswith('model.vision_model.'):w[n.removeprefix('model.vision_model.')]=f.get_tensor(n)
        c=f.get_tensor('model.connector.modality_projection.proj.weight')
    pages=set(r['page'] for r in map(json.loads,(OUT/'inputs.jsonl').open()))
    with (OUT/'results/global_encode.jsonl').open('a') as log,torch.inference_mode():
        for page in sorted(pages):
            p=OUT/'data/image_vectors'/(page+'.pt')
            if p.is_file():continue
            im=ImageOps.pad(Image.open(OUT/'data/images'/(page+'.img')).convert('RGB'),(512,512),method=Image.Resampling.LANCZOS,color='white')
            t=time.perf_counter();torch.save(encode(im,w,c).clone(),p);log.write(json.dumps(dict(page=page,seconds=time.perf_counter()-t))+'\n')
if __name__=='__main__':{'prepare':prepare,'global':global_vectors}[sys.argv[1]]()
