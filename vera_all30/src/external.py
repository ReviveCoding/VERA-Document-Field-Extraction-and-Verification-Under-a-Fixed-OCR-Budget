from common import *
from assets import fetch
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
import fitz
LABEL={'file_date':'Date','foreign_principle_name':'Name of foreign principal','registrant_name':'Name of registrant','registration_num':'Registration number','signer_name':'Name of signer','signer_title':'Title','contract_num':'Contract number','flight_from':'Flight from','flight_to':'Flight to','gross_amount':'Gross amount','tv_address':'Station address'}
def main():
    tree=jread(AS/'vrdu_meta.json');base='https://raw.githubusercontent.com/google-research-datasets/vrdu/'+tree['sha']+'/'
    entries={v['path']:v for v in tree['tree']};docs=[];manifest=[]
    for group in ['registration-form','ad-buy-form']:
        for part in ['main/meta.json','main/dataset.jsonl.gz']:
            dest=AS/group/part;fetch(base+group+'/'+part,dest,entries[group+'/'+part]['size'])
        splitfiles=sorted(v for v in entries if v.startswith(group+'/few_shot-splits/') and 'train_10-' in v and v.endswith('SD_0.json') and ('lv3-unk_' in v or 'unk_template' in v))
        chosen={}
        for path in splitfiles:
            fp=AS/path;fetch(base+quote(path),fp,entries[path]['size']);split=jread(fp)
            test=split['test'];n=12 if group=='registration-form' else 24
            for name in sorted(test,key=lambda name:stable('VERA30-VRDU-v1/'+name))[:n]:chosen[name]=Path(path).stem
        with gzip.open(AS/group/'main/dataset.jsonl.gz','rt') as f:
            for l in f:
                rec=json.loads(l);name=rec['filename']
                if name not in chosen:continue
                p=group+'/main/pdfs/'+name;docs.append((group,chosen[name],name,p,entries[p]['size'],rec['annotations']))
    def process(item):
        group,split,name,rpath,size,ann=item;page='vrdu_'+stable(group+'/'+name)[:16]
        pdf=AS/rpath;fetch(base+quote(rpath),pdf,size)
        dest=CACHE/'pages'/(page+'.json.gz')
        if dest.exists():
            saved=jread(dest);return saved['qs'],dict(page=page,name=name,corpus=group,template=split,fields=len(saved['qs']),sha256=hashlib.sha256(pdf.read_bytes()).hexdigest())
        with fitz.open(pdf) as doc:
            page0=doc[0];scale=min(1.5,1600/max(page0.rect.width,page0.rect.height));im0=page0.get_pixmap(matrix=fitz.Matrix(scale,scale),colorspace=fitz.csGRAY,alpha=False);im=Image.frombytes('L',(im0.width,im0.height),im0.samples)
        fitz.TOOLS.store_shrink(100)
        qs=[];sk=defaultdict(int);w,h=im.size;sc=np.array([w,h,w,h])
        for rec in ann:
            if len(rec)!=2 or not isinstance(rec[0],str):sk['nested']+=1;continue
            field,vals=rec
            if field not in jread(AS/group/'main/meta.json')['entity_name_to_match_func']:continue
            valid=[v for v in vals if isinstance(v,list) and len(v)>=2 and isinstance(v[0],str) and v[0].strip() and v[1] and len(v[1])==5 and v[1][0]==0]
            if len({plain(v[0]) for v in valid})!=1:sk['absent_or_many_first_page']+=1;continue
            v=valid[0];boxes=[list(np.rint(np.asarray(z[1][1:])*sc).astype(int).tolist()) for z in valid];box=boxes[0]
            qs.append(dict(q=qtext(LABEL.get(field,field.replace('_',' '))),answer=v[0].strip(),truth=box,truth_options=boxes,label_box=None,id=page+'-'+field,page=page,split='external',template=split,corpus=group,field=field))
        if qs:
            im.save(CACHE/'images'/(page+'.png'));ws,bb,_,tm=scan(im,3,1)
            jwrite(CACHE/'pages'/(page+'.json.gz'),dict(page=page,source=group,w=w,h=h,ocr=ws,boxes=bb,qs=qs,form=[],scan_seconds=tm))
        return qs,dict(page=page,name=name,corpus=group,template=split,fields=len(qs),excluded=dict(sk),sha256=hashlib.sha256(pdf.read_bytes()).hexdigest())
    outputs=[]
    for n,item in enumerate(docs):
        print('document',n,item[2],flush=True)
        outputs.append(process(item))
        if n%10==0:print(n+1,len(docs),flush=True)
    qs=[v for a,_ in outputs for v in a];jwrite(RES/'external_manifest.json',qs);jwrite(RES/'external_sources.json',[v for _,v in outputs])
    print(len(docs),len(qs),len({q['page'] for q in qs}),flush=True)
if __name__=='__main__':main()
