from common import *
from concurrent.futures import ThreadPoolExecutor
def main():
    excluded={r['page'] for r in records(LEG/'results/ocr_replication_pages.csv')}
    dev={r['id'] for r in records(LEG/'results/ocr_replication_cases.csv') if r['method']=='x1'}
    original=inputs('external');oldids={v['id'] for v in original};stored={v['page']:v for v in original}
    calpages=sorted({v.rsplit('-q',1)[0] for v in dev},key=lambda x:stable('v30-calibration-page/'+x));gatepg=set(calpages[::2])
    with zipfile.ZipFile(LEG/'base/funsd.zip') as z:files=sorted(n for n in z.namelist() if n.startswith('dataset/') and '/annotations/' in n and n.endswith('.json'))
    def process(n):
        page=Path(n).stem;s='training_data' in n;path=CACHE/'pages'/(page+'.json.gz')
        if path.exists():return readpage(page)['qs']
        with zipfile.ZipFile(LEG/'base/funsd.zip') as z:
            form=json.loads(z.read(n))['form'];pix=z.read(n.replace('/annotations/','/images/').replace('.json','.png'))
        ent,pair=entities_pairs(form)
        keys=sorted(pair,key=lambda a:key('field-fit/'+page+str(a)))[:5] if s and page not in excluded else list(pair)
        qs=[]
        for a in keys:
            i=page+'-q'+str(a)
            if s and page in excluded and i not in dev:continue
            split=('fit' if page not in excluded else ('gate' if page in gatepg else 'select')) if s else ('original' if i in oldids else 'additional')
            b=pair[a];qs.append(dict(id=i,page=page,split=split,q=qtext(ent[a]['text']),answer=ent[b]['text'].strip(),truth=ent[b]['box'],label_box=ent[a]['box'],aid=b,qid=a))
        if not qs:return []
        (CACHE/'images'/(page+'.png')).write_bytes(pix);im=Image.open(io.BytesIO(pix)).convert('L')
        if page in stored:ws,bb,tm=stored[page]['ocr'],stored[page]['boxes'],None
        else:ws,bb,_,tm=scan(im,3,1)
        d=dict(page=page,w=im.width,h=im.height,ocr=ws,boxes=bb,qs=qs,form=form,scan_seconds=tm,source='FUNSD')
        jwrite(path,d);return qs
    with ThreadPoolExecutor(5) as ex:qs=[q for b in ex.map(process,files) for q in b]
    jwrite(RES/'funsd_manifest.json',qs)
    from collections import Counter
    print(Counter(q['split'] for q in qs),flush=True);linker()
if __name__=='__main__':main()
