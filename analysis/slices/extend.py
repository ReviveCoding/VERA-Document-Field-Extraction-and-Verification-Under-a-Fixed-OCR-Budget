"""Run after analyze.py, using the same positional arguments."""
import gzip,json,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
root=Path(sys.argv[1] if len(sys.argv)>1 else '.')
out=Path(sys.argv[2] if len(sys.argv)>2 else 'vera_slices')
r=root/'vera_all30/results'
def save(n,v):pd.DataFrame(v).to_csv(out/(n+'.csv'),index=False,float_format='%.6f')
def read(p):return pd.read_csv(p,dtype={'arm':str,'comparator':str})
s=read(out/'paired_slices.csv'); sub=s[(s.arm=='04')&(s.comparator=='02')&(~s.dimension.isin(['all','cohort','form','template']))&s.signflip_p.notna()]
p=sub.signflip_p.sort_values()
s['primary_holm_across_secondary_slices']=np.nan
s.loc[p.index,'primary_holm_across_secondary_slices']=np.minimum(1,np.maximum.accumulate(p.values*np.arange(len(p),0,-1)))
save('paired_slices',s)
F=pd.read_csv(out/'field_slices.csv',keep_default_na=False)
x=pd.read_json(r/'field_records.jsonl.gz',lines=True,dtype={'arm':str,'id':str,'page':str})
# Normalize arm IDs defensively even when a CSV/JSON front end infers numeric values.
x.arm=x.arm.str.zfill(2)
x['ds']=x.split.map(dict(original='FUNSD',additional='FUNSD',external='VRDU',gate='gate',select='select'))
cal=[]
for k in ['21','22','23','24']:
    d=x[x.arm==k];fit=d[d.ds.isin(['gate','select'])]
    f=fit.confidence.to_numpy().clip(0,100)/100; y=fit.em.values
    def loss(params):
        score=params[0]+params[1]*f
        return np.sum(np.logaddexp(0,score)-score*y)+.5*params[1]**2
    b=minimize(loss,[0.,0.],method='BFGS',tol=1e-7).x
    for ds in ['FUNSD','VRDU']:
        z=d[d.ds==ds];f2=z.confidence.to_numpy().clip(0,100)/100;y2=z.em.values
        for tag,pr in [('raw_score',f2),('dev_sigmoid',expit(b[0]+b[1]*f2)),('dev_prevalence',np.repeat(y.mean(),len(y2)))]:
            pr=np.clip(pr,1e-9,1-1e-9);bins=np.minimum((10*pr).astype(int),9);ece=sum((bins==j).mean()*abs(pr[bins==j].mean()-y2[bins==j].mean()) for j in np.unique(bins))
            cal.append(dict(dataset=ds,arm=k,score_type=tag,fit_fields=len(y),fit_positives=sum(y),n=len(y2),intercept=b[0],slope=b[1],brier=np.mean((pr-y2)**2),log_loss=-np.mean(y2*np.log(pr)+(1-y2)*np.log1p(-pr)),ECE10=ece))
save('heldout_calibration',cal)
# Split, duplicate, missingness and integrity checks on the original corpus.
manifest=sum([json.loads((r/z).read_text()) for z in ['funsd_manifest.json','external_manifest.json']],[])
md=pd.DataFrame(manifest);md['key']=md.q.str.lower().str.split().str.join(' ')+'|'+md.answer.str.lower().str.split().str.join(' ')
fit_keys=set(md[md.split=='fit'].key);check=[]
for sp,g in md.groupby('split'):
    check.append(dict(split=sp,fields=len(g),pages=g.page.nunique(),blank_truth=g.answer.str.strip().eq('').sum(),duplicate_IDs=g.id.duplicated().sum(),question_answer_seen_in_fit=g.key.isin(fit_keys).sum() if sp!='fit' else '',repeated_question_answer_within_split=len(g)-g.key.nunique()))
save('data_quality',check)
# Make policy comparisons portable and add a two-cost decision sensitivity.
bud=read(r/'time_budget_with_processing.csv')
save('elapsed_budget_replay',bud[bud.split.isin(['FUNSD522','external'])])
save('threshold_cost_tradeoff',[dict(dataset=j.dataset,arm=j.arm,comparator=j.comparator,benefit_per_fix=1,cost_per_loss=c,net_utility_per_100=100*(j.fix-c*j.loss)/j.n) for j in s[s.dimension=='all'].itertuples() for c in [1,2,5,10]])
two=x[x.arm.isin(['02','04'])&x.ds.isin(['FUNSD','VRDU'])].pivot(index='id',columns='arm',values='em')
F=F.join(two,on='id');F['delta']=F['04']-F['02']
mix=[]
for field in ['truth_length','truth_type','baseline_iou','page_ocr_words']:
    for (frm,val),g in F[F.dataset=='VRDU'].groupby(['form',field]):
        mix.append(dict(form=frm,dimension=field,level=val,n=len(g),docs=g.page.nunique(),base=g['02'].sum(),geo=g['04'].sum(),delta_pp=100*g.delta.mean()))
save('within_form_mix',mix)
# Comparable records from the archived deployed-OCR study, never pooled with primary results.
pr=pd.read_csv(r/'same_522_cross_study.csv.gz',dtype={'page':str,'id':str}).merge(F[['id','truth_length','truth_type','page_ocr_words']],on='id',validate='one_to_one')
assert len(pr)==522
sub=[]
for col in ['truth_length','truth_type','page_ocr_words']:
    for val,g in pr.groupby(col):
        for a,b,m in [('prior_pht_em','prior_plain_lstm_em','EM'),('prior_paired_em','prior_natural_em','EM'),('prior_given_abc_iou','prior_given_direct_iou','provided_candidate_IoU'),('prior_auto_abc_iou','prior_auto_direct_iou','automatic_candidate_IoU')]:
            pairs=g[[a,b]].dropna()
            if len(pairs):sub.append(dict(dimension=col,level=val,model=a,comparator=b,metric=m,n=len(pairs),model_mean=pairs[a].mean(),baseline_mean=pairs[b].mean(),delta=pairs[a].mean()-pairs[b].mean()))
save('separate_prior_study_slices',sub)
# Retain previously measured controlled diagnostics with this analysis.
for name in ['joint_full_grid_comparison','loc_reader_effects','loc_reader_cells','reader_opportunity','paired_contrasts']:
    (out/(name+'.csv')).write_bytes((r/(name+'.csv')).read_bytes())
print('calibration checks',len(cal),'prior slices',len(sub),'eligible secondary tests',len(p))
import zipfile,collections
archive=root/'prior/VERA_Executed_Field_Experiments_2026-11-20.zip'
if not archive.exists():archive=root/'outputs/vera_resumed/VERA_Executed_Field_Experiments_2026-11-20.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='c52464a6c053dacb562a05bbbd83341efb60c8557fd53eb6a32e3cd6e5c5cd0e'
with zipfile.ZipFile(archive) as z:prior=list(map(json.loads,z.read('field_results.jsonl').splitlines()))
assert len(prior)==994
groups=collections.defaultdict(list)
for row in prior:
    n=len(' '.join(row['reference'].lower().split()))
    m={k:v[0] for k,v in row['ocr'].items()}
    m.update(row.get('interventions',{}));m.update({'rerank_'+k:v for k,v in row.get('rerank',{}).items()})
    for dim,val in [('all','all'),('form',row['family']),('answer_in_candidates',row['candidate_contains_answer']),('truth_length','1-5' if n<=5 else '6-15' if n<=15 else '16-35' if n<=35 else '36+')]:
        for a,b in [('geom','directional'),('ocrhist','geom'),('natural','geom'),('paired','natural'),('readable','natural'),('target','natural'),('bayes','natural'),('rerank_pht','rerank_lstm')]:
            if a in m and b in m:groups[row['part'],dim,val,a,b].append((row['doc'],m[a],m[b]))
summary=[]
for key,vs in groups.items():
    docs,inv=np.unique([x[0] for x in vs],return_inverse=True);a=np.array([x[1] for x in vs]);b=np.array([x[2] for x in vs]);diff=a-b;counts=np.bincount(inv);net=np.bincount(inv,weights=diff)
    rng=np.random.default_rng(3591);draws=rng.multinomial(len(docs),np.ones(len(docs))/len(docs),4000)
    lo,hi=np.quantile(100*(draws@net)/(draws@counts),[.025,.975])
    summary.append(dict(zip(['split','dimension','level','arm','comparator'],key),n=len(vs),docs=len(docs),correct=a.sum(),baseline=b.sum(),fix=sum(diff>0),loss=sum(diff<0),delta_pp=diff.mean()*100,lo_pp=lo,hi_pp=hi))
save('separate_prior_994',summary)
