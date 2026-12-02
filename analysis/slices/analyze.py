"""Run from the extracted VERA original records package. Python, numpy, pandas, scipy."""
from pathlib import Path
import collections,csv,gzip,hashlib,json,math,re,string,sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from functools import lru_cache

def norm(x):return ' '.join(x.lower().split())
def confbin(c):return '<50' if c<50 else '50-74' if c<75 else '75-89' if c<90 else '90+'
@lru_cache(None)
def lev(a,b):
    v=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        w=[i]
        for j,d in enumerate(b,1):w.append(min(v[j]+1,w[-1]+1,v[j-1]+(c!=d)))
        v=w
    return v[-1]
def statseed(key):return int(hashlib.sha256(key.encode()).hexdigest()[:8],16)
def ci(v):return np.quantile(v,[.025,.975])
def shape(x):
    digit=any(c.isdigit() for c in x);alpha=any(c.isalpha() for c in x)
    if digit and not alpha:return 'numbers_symbols'
    if digit:return 'letters_digits'
    if alpha:return 'text_no_digits'
    return 'other'
def template(x):return x.split('-train_')[0] if x else 'FUNSD'

def bootstrap_ratios(d, c, iterations, rng):
    nd = len(c)
    probability = np.ones(nd) / nd
    ratios = np.empty((iterations, d.shape[1]))
    for start in range(0, len(ratios), 128):
        end = min(start + 128, len(ratios))
        draws = rng.multinomial(nd, probability, end - start)
        ratios[start:end] = (draws @ d) / (draws @ c)[:, None]
    return ratios


def resample_slice(d, c, tot, rng):
    nd = len(c)
    lo, hi = np.quantile(bootstrap_ratios(d, c, 4000, rng), [.025, .975], axis=0) * 100
    pv = np.full(d.shape[1], np.nan)
    if nd >= 10:
        counts = np.zeros(d.shape[1], dtype=np.int64)
        for start in range(0, 6000, 128):
            size = min(128, 6000 - start)
            signs = rng.integers(0, 2, (size, nd), dtype=np.int16) * 2 - 1
            counts += (np.abs(signs @ d) >= np.abs(tot)).sum(0)
        pv = (1 + counts) / 6001
    return lo, hi, pv


def main(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=True,parents=True)
    r=root/'vera_all30/results'
    def load(name):
        with gzip.open(r/name,'rt') as f:return [json.loads(v) for v in f]
    def save(name,rows):pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.6f')
    records=load('field_records.jsonl.gz');df=pd.DataFrame(records)
    assert len(df)==27170 and not df.duplicated(['id','arm']).any()
    lookup={(z['id'],z['arm']):z for z in records}
    manifest=sum([json.loads((r/x).read_text()) for x in ('funsd_manifest.json','external_manifest.json')],[])
    assert len({q['id'] for q in manifest})==len(manifest)
    splits={sp:{q['page'] for q in manifest if q['split']==sp} for sp in ['fit','gate','select','original','additional','external']}
    assert all(not splits[a]&splits[b] for i,a in enumerate(splits) for b in list(splits)[i+1:] if {a,b}!={'original','additional'})
    trainq={norm(q['q']) for q in manifest if q['split']=='fit'}
    trainpair={(norm(q['q']),norm(q['answer'])) for q in manifest if q['split']=='fit'}
    pages={}
    for p in set(df.page):
        with gzip.open(root/'vera_all30/cache/pages'/(p+'.json.gz'),'rt') as f:
            a=json.load(f);pages[p]=(a['w'],a['h'],len(a['ocr']))
    assert (df[['id','split']].drop_duplicates().split.value_counts().to_dict()==dict(gate=60,select=58,original=93,additional=429,external=287))
    common=sorted(set(df.arm)-{'30'})
    test=df[df.split.isin(['original','additional','external'])]
    base=test[test.arm=='02'].copy().sort_values('id').reset_index(drop=True)
    ids=base.id.tolist(); N=len(ids)
    def domain(split):return 'VRDU' if split=='external' else 'FUNSD'
    features=[]
    for z in base.to_dict('records'):
        truth=norm(z['truth']);w,h,words=pages[z['page']];l,t,rr,b=z['truth_boxes_px'][0];x=(rr+l)/2/w;y=(t+b)/2/h
        area=(rr-l)*(b-t)/(w*h);ql=norm(z['question']);n=len(truth)
        features.append(dict(dataset=domain(z['split']),cohort=z['split'],form=z['corpus'],template=template(z['template']),field=z['field'] or ql.split('"')[1] if '"' in ql else z['field'] or ql,truth_length='1-5' if n<=5 else '6-15' if n<=15 else '16-35' if n<=35 else '36+',truth_tokens='1' if len(truth.split())==1 else '2-4' if len(truth.split())<=4 else '5+',truth_type=shape(truth),page_ocr_words='0-100' if words<=100 else '101-250' if words<=250 else '251+',target_vertical='upper' if y<1/3 else 'middle' if y<2/3 else 'lower',target_horizontal='left' if x<.5 else 'right',target_area='<0.1%' if area<.001 else '0.1-0.5%' if area<.005 else '0.5%+',baseline_iou='zero' if z['field_iou']==0 else '(0,.5)' if z['field_iou']<.5 else '.5+',baseline_confidence=confbin(z['confidence']),baseline_raw_empty=str(not bool(norm(z['raw']))),multiple_evidence=str(len(z['truth_boxes_px'])>1),train_question='seen' if ql in trainq else 'unseen',train_question_answer='seen' if (ql,truth) in trainpair else 'unseen',form_by_length=z['corpus']+' / '+('<=15' if n<=15 else '16+'),type_by_length=shape(truth)+' / '+('<=15' if n<=15 else '16+')))
    F=pd.DataFrame(features);F.insert(0,'id',ids);F.insert(1,'page',base.page)
    save('field_slices',F)
    # Per-arm endpoints on the same fields.
    em=np.array([[lookup[i,k]['em'] for k in common] for i in ids]);ks={a:j for j,a in enumerate(common)}
    comparisons=[(a,'02') for a in common if a!='02']+[('18','17'),('17','16'),('15','14'),('13','11'),('10','08'),('10','06'),('24','21'),('22','21'),('20','18'),('08','07'),('09','08')]
    left=np.array([ks[a] for a,b in comparisons]);right=np.array([ks[b] for a,b in comparisons])
    gains=em[:,left]-em[:,right]
    slices=[]; documents=[]; stability=[]; textmetrics=[]; errors=[]; cal=[]; rel=[]; select=[]; gate=[]; shift=[]
    def slice_rows(ix,ds,dim,val):
        pg,ixpg=np.unique(F.page.iloc[ix],return_inverse=True);nd=len(pg);n=len(ix)
        c=np.bincount(ixpg);d=np.zeros((nd,len(left)),int);np.add.at(d,ixpg,gains[ix])
        hits=em[ix].sum(0);fx=(gains[ix]>0).sum(0);loss=(gains[ix]<0).sum(0);tot=d.sum(0)
        lo=np.full(len(left),np.nan);hi=lo.copy();pv=lo.copy()
        if nd>=2:
            rng=np.random.default_rng(statseed(ds+dim+str(val)))
            lo, hi, pv = resample_slice(d, c, tot, rng)
        for j,(a,b) in enumerate(comparisons):
            slices.append(dict(dataset=ds,dimension=dim,level=val,arm=a,comparator=b,n=n,docs=nd,correct=hits[ks[a]],ref_correct=hits[ks[b]],fix=fx[j],loss=loss[j],delta_pp=100*tot[j]/n,lo_pp=lo[j],hi_pp=hi[j],document_macro_delta_pp=100*(d[:,j]/c).mean(),signflip_p=pv[j]))
            if dim=='all':
                loo=100*(tot[j]-d[:,j])/(n-c)
                stability.append(dict(dataset=ds,arm=a,comparator=b,micro_delta_pp=100*tot[j]/n,macro_delta_pp=100*(d[:,j]/c).mean(),positive_docs=(d[:,j]>0).sum(),flat_docs=(d[:,j]==0).sum(),negative_docs=(d[:,j]<0).sum(),docs=nd,leave_one_doc_low=loo.min(),leave_one_doc_high=loo.max()))
                for u,count,delta in zip(pg,c,d[:,j]):documents.append(dict(dataset=ds,page=u,arm=a,comparator=b,n=count,net=delta))
    for ds in ['FUNSD','VRDU']:
        ix=np.flatnonzero(F.dataset==ds);slice_rows(ix,ds,'all','all')
        for col in F.columns[3:]:
            for level,g in F.iloc[ix].groupby(col,sort=True):
                if col=='field' and ds=='FUNSD' and len(g)<5:continue
                slice_rows(g.index.to_numpy(),ds,col,level)
        for a in common:
            rows=[lookup[ids[i],a] for i in ix];truth=[norm(z['truth']) for z in rows];p=[norm(z['prediction']) for z in rows]
            dist=[lev(x,y) for x,y in zip(p,truth)]
            textmetrics.append(dict(dataset=ds,arm=a,n=len(ix),exact=sum(z['em'] for z in rows),anls=np.mean([z['anls'] for z in rows]),char_error_rate=sum(dist)/sum(map(len,truth)),alnum_only_nonempty_exact=sum(bool(re.sub(r'[\W_]+','',y)) and re.sub(r'[\W_]+','',x)==re.sub(r'[\W_]+','',y) for x,y in zip(p,truth)),blank=sum(not x for x in p),p50_region_seconds=np.median([z['reader_seconds'] for z in rows]),p95_region_seconds=np.quantile([z['reader_seconds'] for z in rows],.95)))
            cats=collections.Counter()
            for z in rows:
                if z['em']:continue
                cat='no_chosen_field_overlap' if z['field_iou']==0 else 'partial_chosen_overlap' if z['field_iou']<.5 else 'overlapping_field_blank' if not norm(z['prediction']) else 'overlapping_field_wrong_nonblank'
                cats[cat]+=1
            for cat,num in cats.items():errors.append(dict(dataset=ds,arm=a,category=cat,n=num,share_errors=num/(len(rows)-sum(z['em'] for z in rows))))
            fresh=np.array([norm(z['raw'])==norm(z['truth']) for z in rows])
            first=np.array([norm(z['first_text'])==norm(z['truth']) for z in rows]);accepted=np.array([z['accepted'] for z in rows])
            gate.append(dict(dataset=ds,arm=a,accepted=accepted.sum(),fixes_by_accepting=(accepted&fresh&~first).sum(),losses_by_accepting=(accepted&~fresh&first).sum(),missed_fixes=(~accepted&fresh&~first).sum(),avoided_losses=(~accepted&~fresh&first).sum()))
        for a in ('21','22','23','24'):
            rr=[lookup[ids[i],a] for i in ix];y=np.array([z['em'] for z in rr]);s=np.clip(np.array([z['confidence'] for z in rr])/100,0,1)
            bins=np.minimum((s*10).astype(int),9);ece=0
            for j in np.unique(bins):
                m=bins==j;ece+=m.mean()*abs(s[m].mean()-y[m].mean())
                rel.append(dict(dataset=ds,arm=a,lower=j/10,n=m.sum(),mean_conf=s[m].mean(),accuracy=y[m].mean()))
            auc=(rankdata(s)[y==1].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(1-y).sum()) if len(set(y))==2 else np.nan
            cal.append(dict(dataset=ds,arm=a,n=len(y),confidence_auc=auc,Brier=np.mean((s-y)**2),ECE10=ece))
            for cutoff in [0,.5,.75,.9,.95]:
                m=s>=cutoff;select.append(dict(dataset=ds,arm=a,threshold=cutoff,retained=m.sum(),n=len(y),coverage=m.mean(),accepted_correct=y[m].sum(),accuracy=y[m].mean() if m.any() else np.nan))
    sp=pd.DataFrame(slices);sp['holm_p_within_family']=np.nan
    for _,g in sp[sp.signflip_p.notna()].groupby(['dataset','dimension','arm','comparator']):
        p=g.signflip_p.sort_values();sp.loc[p.index,'holm_p_within_family']=np.minimum(1,np.maximum.accumulate(p.values*np.arange(len(p),0,-1)))
    save('paired_slices',sp);save('page_changes',documents);save('robustness',stability);save('text_and_latency',textmetrics);save('error_composition',errors);save('confidence_summary',cal);save('confidence_bins',rel);save('selective_accuracy',select);save('approval_outcomes',gate)
    for col in ['truth_length','truth_type','truth_tokens','target_area','target_vertical','page_ocr_words','baseline_iou','baseline_confidence','train_question']:
        tab=pd.crosstab(F[col],F.dataset,normalize='columns')
        p,q=tab.FUNSD.values,tab.VRDU.values;mix=(p+q)/2
        def kl(a,b):
            positive=a>0;return (a[positive]*np.log2(a[positive]/b[positive])).sum()
        js=(kl(p,mix)+kl(q,mix))/2
        for v,row in tab.iterrows():shift.append(dict(dimension=col,level=v,FUNSD_share=row.FUNSD,VRDU_share=row.VRDU,JS_divergence_bits=js))
    save('distribution_shift',shift)
    # Direct difference between independent form-family effects (same method pair, page resampling in each family).
    fx=[]
    for form in ['registration-form','ad-buy-form']:
        g=F[F.form==form];d=g.assign(delta=gains[g.index,comparisons.index(('04','02'))]).groupby('page').delta.agg(['sum','size'])
        rng=np.random.default_rng(statseed(form))
        fx.append((bootstrap_ratios(d['sum'].to_numpy()[:, None], d['size'].to_numpy(), 10000, rng)[:, 0],d['sum'].sum()/d['size'].sum()))
    samples=100*(fx[0][0]-fx[1][0]);save('form_interaction',[dict(delta_difference_pp=100*(fx[0][1]-fx[1][1]),ci_low=ci(samples)[0],ci_high=ci(samples)[1])])
    # Within-error exploratory paired forensic records using original field IDs; no new OCR.
    decisions=[]
    for i,z in enumerate(ids):
        A=lookup[z,'02'];B=lookup[z,'04']
        if A['em']!=B['em']:
            decisions.append(dict(id=z,page=A['page'],dataset=F.dataset[i],form=F.form[i],field=F.field[i],change='fix' if B['em'] else 'loss',truth=A['truth'],baseline=A['prediction'],geo=B['prediction'],baseline_iou=A['field_iou'],geo_iou=B['field_iou'],baseline_accept=A['accepted'],geo_accept=B['accepted']))
    save('geo_discordant_items',decisions)
    # External family-mix standardization and linguistic error sensitivity.
    std=[]
    for mix in [0,.25,.5,.75,1,108/287]:
        std.append(dict(registration_share=mix,weighted_paired_delta_pp=100*(mix*fx[0][1]+(1-mix)*fx[1][1])))
    save('form_mix_sensitivity',std)
    # Primary output checks with the original locked score table.
    ss=pd.read_csv(r/'arm_summary.csv',dtype={'arm':str})
    for i in sp[sp.dimension=='all'].itertuples():
        z=ss[(ss.arm==i.arm)&(ss.split==('FUNSD522' if i.dataset=='FUNSD' else 'external'))].iloc[0]
        assert i.correct==z.exact and i.n==z.n and i.correct-i.ref_correct==i.fix-i.loss
    assert len(ids)==809 and sum(v['n'] for v in errors if v['arm']=='04')==809-89-82
    print('verified',len(sp),'contrasts',N,'questions',len(decisions),'flips')


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("vera_slices")
    main(root, out)
