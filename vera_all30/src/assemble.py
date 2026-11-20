from regions import *
from featurize import path_for
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib

def crop_variants(action,pg):
    rect=rect_for(action,pg);l,t,r,d=rect;w=pg['w'];e=max(1,round(min(.70*(d-t),.035*w)))
    return [rect,clean_rect((l-e,t,r+e,d),w,pg['h']),right_crop(rect,w)]
def pair_x(r,rect,pg):
    scale=np.asarray([pg['w'],pg['h']]*2);b=np.array(rect)/scale;anchor=r['anchor'];wh=b[2:]-b[:2]
    return np.r_[r['feat'][0],b,wh,b[:2]-anchor[:2],np.log1p(100*wh.prod())]
def paired_train(truth):
    from interventions import compatible
    from collections import defaultdict
    controls=jread(RES/'edit_controls.json')
    pages=defaultdict(set)
    for o in controls:pages[o['page']].add(o['pair'])
    basepath=CACHE/'paired_fit';basepath.mkdir(exist_ok=True)
    jobs=[]
    for page,pairs in sorted(pages.items()):
        path=basepath/(page+'.json.gz')
        if path.exists():continue
        jobs.append((page,pairs,path))
    def process(job):
        page,pairs,path=job;pg=readpage(page);im=img(page);ents={e['id']:e for e in pg['form']};answers=[e for e in ents.values() if e['label']=='answer' and e['text'].strip()];rr=page_rows(page)
        queue={};observed=[]
        for pair in sorted(pairs):
            ia,ib=pair.split('__');qa,qb=truth[ia],truth[ib];a,b=ents[qa['aid']],ents[qb['aid']]
            donors=[d for d in answers if compatible(a,d) and compatible(b,d)]
            donor=min(donors,key=lambda d:abs(math.log(area(d['box'])/area(a['box'])))+abs(math.log(area(d['box'])/area(b['box']))))
            views={'clean':im}
            for q in (qa,qb):
                box=q['truth'];v=im.copy()
                v.paste(im.crop(donor['box']).resize((box[2]-box[0],box[3]-box[1]),Image.Resampling.LANCZOS),box[:2])
                views[q['id']]=v
            for q,n in [(qa,qb),(qb,qa)]:
                row=rr[q['id']];act=dict(box=row['box'][0].tolist());fv=row['base']
                for ci,rect in enumerate(crop_variants(act,pg)):
                    events=[]
                    for view in ['clean',q['id'],n['id']]:
                        k=(view,rect,donor['id'] if view!='clean' else None)
                        if k not in queue:
                            ws,_,cs,sec=scan(views[view].crop(rect),7,3)
                            queue[k]=(' '.join(ws),float(np.mean(cs)) if cs else 0.,sec)
                        events.append(queue[k])
                    clean,tgt,ngh=events
                    label=float(plain(guard(clean[0],clean[1],fv))==plain(q['answer']))+.45*(plain(tgt[0])==plain(donor['text']))-.45*(plain(ngh[0])==plain(donor['text']))
                    observed.append(dict(id=q['id'],pair=pair,variant=ci,rect=list(rect),obs=events,donor=donor['text'],label=label,x=pair_x(row,rect,pg).tolist()))
        jwrite(path,dict(observed=observed,physical=len(queue),seconds=sum(z[2] for z in queue.values())))
    with ThreadPoolExecutor(2) as ex:list(ex.map(process,jobs))
    data=[jread(p) for p in sorted(basepath.glob('*.json.gz'))];obs=[o for p in data for o in p['observed']]
    model=make_pipeline(StandardScaler(),Ridge(alpha=30)).fit([o['x'] for o in obs],[o['label'] for o in obs])
    joblib.dump(model,RES/'paired_reconstructed.joblib')
    jwrite(RES/'pair_rebuild.json.gz',dict(observations=obs,physical=sum(p['physical'] for p in data),seconds=sum(p['seconds'] for p in data)))
    return model

def page_rows(page):
    with gzip.open(path_for(page),'rb') as f:return {r['id']:r for r in pickle.load(f)}
def rect_action(act,rect):return dict(act,rect=list(rect),right=False)
def fixed_rect(act,pg):return tuple(act['rect']) if 'rect' in act else rect_for(act,pg)
def collect(which):
    man=jread(RES/'funsd_manifest.json')+jread(RES/'external_manifest.json');truth={r['id']:r for r in man}
    if which=='pairfit':paired_train(truth);return
    cases=jread(CACHE/'actions.json.gz');jobs=[];result={};pgs=defaultdict(list)
    for c in cases:pgs[c['page']].append(c)
    pairmodel=joblib.load(RES/'paired_reconstructed.joblib') if which=='pair' else None
    geo_phase=which in ('geo','geo_funsd')
    for page,rs in sorted(pgs.items()):
        if which=='geo_funsd' and page.startswith('vrdu_'):continue
        pg=readpage(page);rows=page_rows(page)
        gp=CACHE/'geo'/(page+'.json.gz')
        if geo_phase and not gp.exists():continue
        gpdata=jread(gp)['results'] if geo_phase else {}
        for c in rs:
            i=c['id'];aa=c['actions'];row=rows[i];targets={}
            if which=='base':
                targets={**aa,**{'05':static_actions(truth[i],row,pg)['05']}}
            if geo_phase:
                for k,z in enumerate(gpdata.get(i) or []):
                    targets['04'+str(k)]=dict(box=z['b'],base=z['base'],right=False,score=z['score'],index=-1)
                if not targets:
                    for k in (0,1):targets['04'+str(k)]=dict(aa['01'],base='',score=-99.)
            if which=='pair':
                opts=crop_variants(aa['01'],pg);pred=pairmodel.predict([pair_x(row,a,pg) for a in opts]);j=int(np.argmax(pred));targets['03R']=dict(rect_action(aa['01'],opts[j]),variant=j,score=float(pred[j]))
            for k,act in targets.items():
                act['rect']=list(fixed_rect(act,pg))
                for reader in (['psm7','psm6'] if k in ('02','05','15') else ['psm7']):
                    jobs.append((page,act['rect'],reader))
            result[i]=targets
    jwrite(CACHE/('menu_'+which+'.json.gz'),result)
    if which=='base':
        static_keys={(c['page'],tuple(result[c['id']][k]['rect']),reader) for c in cases if c['split']!='external' for k in ('01','02','05') for reader in (('psm7','psm6') if k in ('02','05') else ('psm7',))}
        jobs=[(p,r,m) for p,r,m in jobs if (p,tuple(r),m) not in static_keys]
    if geo_phase:
        import fcntl
        with (CACHE/'geo_region_reads.lock').open('w') as fr:
            fcntl.flock(fr,fcntl.LOCK_EX);read_many(jobs)
    else:read_many(jobs)
    print(which,len(result),flush=True)
if __name__=='__main__':collect(sys.argv[1])
