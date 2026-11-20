"""Replay the original all-training-pages linker as a secondary comparison on official test IDs only."""
from common import *
from regions import read_many,dbconn,rkey
import joblib
def main():
    man=[q for q in jread(RES/'funsd_manifest.json') if q['split'] in ('original','additional')]
    file=CACHE/'historical_linker.joblib'
    if not file.exists():
        model=train(None,str(RES/'historical_fit.json'));joblib.dump(model,file)
    else:model=joblib.load(file)
    by=defaultdict(list)
    for q in man:by[q['page']].append(q)
    events=[];jobs=[]
    for p,qs in sorted(by.items()):
        pg=readpage(p);d=dict(ocr=pg['ocr'],boxes=pg['boxes']);info=proposals(d);w,h=pg['w'],pg['h']
        for q in qs:
            d['q']=q['q'];xx,take=features(d,info)
            if not len(take):continue
            j=take[int(np.argmax(model.predict(xx)))];b=info[1][j];first=info[0][j];box=bbox_crop(b,w,h);a=right_crop(box,w)
            for name,rect in [('historical_01',box),('historical_02',a)]:
                events.append(dict(id=q['id'],page=p,split=q['split'],arm=name,truth=q['answer'],truth_box=q['truth'],field_box=b.tolist(),read_box=rect,first_text=first))
                jobs.append((p,rect,'psm7'))
    read_many(jobs,2);c=dbconn();raw={(p,r):(v,k,z) for p,r,v,k,z in c.execute("select page,rect,raw,conf,secs from reads where reader='psm7'")};c.close()
    for r in events:
        v,k,z=raw[r['page'],rkey(r['read_box'])];r.update(raw=v,confidence=k,reader_seconds=z,prediction=guard(v,k,r['first_text']));r['exact'],r['anls']=scores(r['prediction'],[r['truth']])
    jwrite(RES/'historical_fullfit_records.json.gz',events)
    print([(arm,sp,sum(r['exact'] for r in events if r['arm']==arm and r['split']==sp)) for arm in ('historical_01','historical_02') for sp in ('original','additional')],flush=True)
if __name__=='__main__':main()
