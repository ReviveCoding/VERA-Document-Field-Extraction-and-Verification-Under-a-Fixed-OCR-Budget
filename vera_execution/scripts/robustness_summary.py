"""Paired uncertainty and strong cross-pipeline baselines, without changing locked operating rules."""
import csv,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
from doc_score import interval,cp
from doc_inputs import ROOT,key
def main():
    out=ROOT/'results';sc=pd.read_csv(out/'doc_scored.csv');sp=pd.read_csv(out/'ocr_span_baseline.csv');sp['arm']='ocr_span';df=pd.concat([sc[sc.arm.isin(['V','VO','O'])][['id','group','split','arm','em','anls']],sp[['id','group','split','arm','em','anls']]],ignore_index=True)
    dev=df[df.split=='dev'].groupby('arm').em.mean();arm=dev.idxmax()
    test=df[df.split=='test'];w=test.pivot(index=['id','group'],columns='arm',values='em');av=test.pivot(index=['id','group'],columns='arm',values='anls')
    primary=pd.read_csv(out/'doc_primary_rows.csv').query("policy=='gain'").set_index(['id','group']).reindex(w.index);g=w.index.get_level_values('group');records=[]
    for name in list(w)+['gain_50']:
        a=primary.correct if name=='gain_50' else w[name];d=(a-w[arm]).values;lo,hi=interval(d,g)
        records.append(dict(method=name,best_static_on_dev=arm,dev_static_em=float(dev[name]) if name in dev else None,n=len(a),correct=int(a.sum()),em=a.mean(),delta_vs_dev_static=d.mean(),lo=lo,hi=hi))
    pd.DataFrame(records).to_csv(out/'doc_strong_cross_pipeline.csv',index=False)
    gateframe=pd.concat([sc[sc.arm.isin(['V','VO','O'])][['arm','split','group','id','confidence','em']],sp[['arm','split','group','id','confidence','em']]],ignore_index=True);grecs=[]
    for name,a in gateframe.groupby('arm'):
        groups=a.assign(order=a.id.map(lambda s:key('rep'+s))).sort_values('order').drop_duplicates(['split','group'])
        devg=groups[groups.split=='dev'];calg=groups[groups.split=='cal'];testg=groups[groups.split=='test']
        for alpha in [.05,.10,.20]:
            good=[]
            for cut in sorted(set(devg.confidence)):
                aa=devg[devg.confidence>=cut]
                if len(aa)>0 and 1-aa.em.mean()<=alpha:good.append(cut)
            cut=min(good) if good else 2.;calset=calg[calg.confidence>=cut];ncal=len(calset);errors=int((1-calset.em).sum());upper=cp(errors,ncal,.05/12)
            ok=ncal>0 and upper<=alpha;before=testg[testg.confidence>=cut];grecs.append(dict(arm=name,target=alpha,dev_cut=cut,cal_n=ncal,cal_errors=errors,upper=upper,qualifies=int(ok),test_n=len(testg),test_accepted=len(before) if ok else 0,test_accepted_before_gate=len(before)))
    pd.DataFrame(grecs).to_csv(out/'doc_static_gates.csv',index=False)

    fq=[]
    for f in ['doc_native_O_validation.jsonl','doc_uncached_timing.jsonl']:
        p=out/f
        if not p.exists():continue
        native=pd.DataFrame([json.loads(s) for s in p.read_text().splitlines()])
        new=pd.DataFrame([json.loads(s) for s in (out/'doc_generations.jsonl').read_text().splitlines()])
        both=native.merge(new,on=['id','arm'],suffixes=('_native','_split'),validate='one_to_one')
        fq.append(dict(native_source=f,n=len(both),identical_string=(both.answer_native==both.answer_split).sum(),mean_abs_conf=np.mean(abs(both.confidence_native-both.confidence_split))))
    pd.DataFrame(fq,columns=['native_source','n','identical_string','mean_abs_conf']).to_csv(out/'doc_execution_equivalence.csv',index=False)
    dt=pd.read_csv(out/'digit_paired_selected.csv')
    dg=[]
    for (cond,t),a in dt.groupby(['condition','screen']):
        w=a.pivot(index=['seed','image_id'],columns='policy',values='wrong')
        for base in ['flag','uncertainty']:
            d=(w[base]-w.learned).values;lo,hi=interval(d,w.index.get_level_values('image_id'))
            dg.append(dict(condition=cond,screen=t,base=base,n_rows=len(d),unique_images=w.index.get_level_values('image_id').nunique(),delta=d.mean(),lo=lo,hi=hi))
    pd.DataFrame(dg).to_csv(out/'digit_paired_intervals.csv',index=False)
    # Jointly count repaired and newly damaged answers by phase for all eligible question types.
    inp=[json.loads(x) for x in (ROOT/'data'/'inputs.jsonl').open()];qq={r['id']:r['q'].lower() for r in inp}
    w=test.pivot(index=['id','group'],columns='arm',values='em');rows=[]
    conditions={'all':lambda q:True,'date':lambda q:'date' in q or 'when' in q,'amount/count':lambda q:any(z in q for z in ['amount','how many','number']),'person/name':lambda q:any(z in q for z in ['who','name']),'where/address':lambda q:any(z in q for z in ['where','address','location'])}
    for name,c in conditions.items():
        a=w.loc[[c(qq[k]) for k in w.index.get_level_values('id')]];diff=a.VO-a.V
        if len(a):rows.append(dict(group=name,n=len(a),sources=a.index.get_level_values('group').nunique(),V_correct=a.V.sum(),VO_correct=a.VO.sum(),repairs=(diff>0).sum(),harms=(diff<0).sum(),delta=diff.mean()))
    pd.DataFrame(rows).to_csv(out/'doc_question_groups.csv',index=False)
if __name__=='__main__':main()
