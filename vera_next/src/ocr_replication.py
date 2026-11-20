"""Confirm a locked OCR upgrade on disjoint FUNSD source pages with a refitted linker."""
import io,zipfile
import numpy as np
import pandas as pd
from PIL import Image
from measure import *
from field_linker import train,proposals,features
from ocr_repair import scan,region
from box_document import metrics
def main():
    z=zipfile.ZipFile(HERE/'base/funsd.zip');pages=sorted(Path(n).stem for n in z.namelist() if n.startswith('dataset/training_data/annotations/') and n.endswith('.json'))
    olddev=set(sorted(pages,key=lambda s:key('field-dev/'+s))[:30]);held=sorted(set(pages)-olddev,key=lambda s:key('vera-OCR-external-replication/'+s))[:60]
    assert len(held)==60 and not set(held)&olddev
    model=train(set(held),'field_replication_fit.json');cases=[];times=[];manifest=[]
    for page in held:
        ents={e['id']:e for e in json.loads(z.read('dataset/training_data/annotations/'+page+'.json'))['form']};pairs={}
        for e in ents.values():
            for a,b in e['linking']:
                if a not in ents or b not in ents:continue
                if ents[a]['label']=='answer' and ents[b]['label']=='question':a,b=b,a
                if ents[a]['label']=='question' and ents[b]['label']=='answer':pairs.setdefault(a,set()).add(b)
        eligible=[(a,next(iter(bs))) for a,bs in pairs.items() if len(bs)==1 and ents[a]['text'].strip() and all(ents[b]['text'].strip() for b in bs)]
        selected=sorted(eligible,key=lambda ab:key('field-reread-repl/'+page+'/'+str(ab[0])))[:2]
        manifest.append(dict(page=page,fields=len(selected),in_fit=0))
        if not selected:continue
        im=Image.open(io.BytesIO(z.read('dataset/training_data/images/'+page+'.png')));w,h=im.size
        for scale in (1,2):
            ws,bb,cc,secs=scan(im,3,scale);nm='x'+str(scale);times.append(dict(page=page,method=nm,seconds=secs))
            rr=dict(ocr=ws,boxes=bb);info=proposals(rr)
            for a,b in selected:
                ref=[ents[b]['text'].strip()];goldbox=np.array(ents[b]['box'])/np.array([w,h,w,h]);i=page+'-q'+str(a);rr['q']='What is the value of the field "'+ents[a]['text'].strip().rstrip(':')+'"?'
                X,take=features(rr,info);kk=take[np.argmax(model.predict(X))] if len(take) else None
                value,box=(info[0][kk],info[1][kk]) if kk is not None else ('',np.array([0,0,0,0.]))
                opts=[(nm,value)]
                if scale==1:
                    v,conf,t=region(im,box) if kk is not None else ('',0.,0.);times.append(dict(page=page,method='roi',seconds=t));opts.append(('roi_guard',v if v and conf>=75 else value))
                for method,ans in opts:
                    em,an=scores(ans,ref);iou=metrics(box,goldbox)[0] if kk is not None else 0.
                    cases.append(dict(page=page,id=i,method=method,answer=ans,em=em,anls=an,iou=iou))
    saveframe('ocr_replication_cases.csv',cases);saveframe('ocr_replication_pages.csv',manifest);saveframe('ocr_replication_cost.csv',times)
    df=pd.DataFrame(cases);time=pd.DataFrame(times).groupby('method').seconds.sum();base=df[df.method=='x1'].set_index('id');out=[]
    for method,a in df.groupby('method'):
        a=a.set_index('id');b=base.reindex(a.index);out.append(dict(method=method,n=len(a),pages=a.page.nunique(),correct=a.em.sum(),anls=a.anls.mean(),iou=a.iou.mean(),ocr_seconds=time['x1']+time['roi'] if method=='roi_guard' else time[method],**differences(a.em,b.em,a.page)))
    saveframe('ocr_replication_summary.csv',out);print(pd.DataFrame(out).to_string(index=False),flush=True)
if __name__=='__main__':main()
