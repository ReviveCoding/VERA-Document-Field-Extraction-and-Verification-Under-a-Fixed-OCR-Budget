from common import *
import statistics
import sqlite3
from functools import lru_cache
NBOOT=4000
def write_csv(path,items):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def grouped(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['arm'],r['split']].append(r)
    for arm in sorted({r['arm'] for r in rows}):
        if (arm,'original') in groups:groups[arm,'FUNSD522']=groups[arm,'original']+groups[arm,'additional']
    return groups
@lru_cache(maxsize=8)
def _bootstrap_plan(pages, draws):
    # Page order determines how field-level differences map back to documents.
    _, page_index = np.unique(pages, return_inverse=True)
    page_sizes = np.bincount(page_index)
    rng = np.random.default_rng(40631)
    sample = rng.integers(0, len(page_sizes), size=(draws, len(page_sizes)))
    return page_index, sample, page_sizes[sample].sum(axis=1)


def bootstrap(vals, groups):
    page_index, sample, denominators = _bootstrap_plan(tuple(groups), NBOOT)
    totals = np.bincount(page_index, weights=vals)
    means = totals[sample].sum(axis=1) / denominators
    return np.quantile(means, [.025, .975]).tolist()


def contrast(left,right):
    right={r['id']:r for r in right};d=[r['em']-right[r['id']]['em'] for r in left]
    delta=float(np.mean(d));lo,hi=bootstrap(d,[r['page'] for r in left]);di=[r['field_iou']-right[r['id']]['field_iou'] for r in left];ilo,ihi=bootstrap(di,[r['page'] for r in left])
    return dict(n=len(d),fix=d.count(1),loss=d.count(-1),delta_pp=100*delta,ci_low_pp=100*lo,ci_high_pp=100*hi,delta_field_iou=np.mean(di),field_iou_low=ilo,field_iou_high=ihi)
def main():
    with gzip.open(RES/'field_records.jsonl.gz','rt') as f:rows=[json.loads(l) for l in f]
    g=grouped(rows);summary=[];contr=[];bud=[];routed=[]
    for (k,s),group in sorted(g.items()):
        d=contrast(group,g['02',s]);npages=len({r['page'] for r in group})
        summary.append(dict(arm=k,split=s,documents=npages,n=len(group),exact=sum(r['em'] for r in group),em_pct=100*np.mean([r['em'] for r in group]),anls=np.mean([r['anls'] for r in group]),field_iou=np.mean([r['field_iou'] for r in group]),read_iou=np.mean([r['read_iou'] for r in group]),field_iou50=sum(r['field_iou']>=.5 for r in group),raw_exact=sum(plain(r['raw'])==plain(r['truth']) for r in group),first_exact=sum(plain(r['first_text'])==plain(r['truth']) for r in group),accepted=sum(r['accepted'] for r in group),net_fixes=d['fix'],losses=d['loss'],delta_vs02_pp=d['delta_pp'],ci_lo_vs02_pp=d['ci_low_pp'],ci_hi_vs02_pp=d['ci_high_pp'],read_calls=len(group),page_ocr_calls=npages,reader_seconds=sum(r['reader_seconds'] for r in group),mean_reader_seconds=np.mean([r['reader_seconds'] for r in group]),serial_shared_page_ocr_seconds=sum({r['page']:r['shared_page_ocr_seconds'] for r in group}.values()),serial_geo_seconds=sum({r['page']:r['shared_geo_seconds'] for r in group}.values())))
        for src in sorted({(r['loc'],r['reader']) for r in group}):
            if k not in ('25','28','29','30'):continue
            sub=[r for r in group if (r['loc'],r['reader'])==src];routed.append(dict(arm=k,split=s,location=src[0],reader=src[1],n=len(sub),exact=sum(r['em'] for r in sub),accepted=sum(r['accepted'] for r in sub)))
    comparisons=[('02','01'),('03R','02'),('04','02'),('05','02'),('07','06'),('08','07'),('09','08'),('10','08'),('11','01'),('12','01'),('13','11'),('13','12'),('14','01'),('15','14'),('17','16'),('18','17'),('19','18'),('20','18'),('22','21'),('23','21'),('24','21'),('25','21'),('27','26'),('28','27'),('29','28'),('29','02')]
    for a,b in comparisons:
        for s in ['gate','select','original','additional','FUNSD522','external']:
            contr.append(dict(arm=a,comparator=b,split=s,**contrast(g[a,s],g[b,s])))
    # Equal per-document incremental wall-clock allowance with a common first-pass prediction.
    # Use the actual recorded decoder and optional relation time; replay excludes I/O, selector and router overhead.
    for s in ['original','additional','FUNSD522','external']:
        base={r['id']:r for r in g['02',s]}
        for k in sorted({a for a,b in g if b==s}):
            pg=defaultdict(list)
            for r in g[k,s]:pg[r['page']].append(r)
            for allowance in (.10,.25,.50,1.,2.):
                hits=0;done=0;tspent=0.;pages=0
                for rs in pg.values():
                    rs=sorted(rs,key=lambda r:stable('VERA-deadline/'+r['id']));limit=allowance*len(rs)
                    # Before inference complete the common frozen baseline has its first-pass answer.
                    used=min(rs[0]['shared_geo_seconds'],limit);pages+=1
                    for r in rs:
                        budget=max(0,limit-used)
                        if r['reader_seconds']<=budget:
                            done+=1;used+=r['reader_seconds'];hits+=r['em']
                        else:
                            used=limit
                            hits+=int(plain(base[r['id']]['first_text'])==plain(r['truth']))
                    tspent+=used
                bud.append(dict(arm=k,split=s,per_field_seconds=allowance,documents=pages,n=len(base),exact=hits,reads_finished=done,total_charged_incremental_seconds=tspent))
    miss=[];strata=[]
    for s in ['FUNSD522','external']:
        ref={r['id']:r for r in g['02',s]}
        for a in ['02','04','05','06','13','14','15','17','18','23','24','29']:
            for loc in [False,True]:
                sub=[r for r in g[a,s] if (r['field_iou']>=.5)==loc]
                miss.append(dict(arm=a,split=s,field_iou_at_least_half=int(loc),n=len(sub),exact=sum(r['em'] for r in sub),raw_exact=sum(plain(r['truth'])==plain(r['raw']) for r in sub)))
        for k in ['02','04','06','15','18','24','29','30']:
            if (k,s) not in g:continue
            for axis in ['corpus','template','field']:
                vals={r[axis] for r in g[k,s]}-{''}
                for val in sorted(vals):
                    subset=[r for r in g[k,s] if r[axis]==val];strata.append(dict(arm=k,split=s,group_type=axis,group=val,**contrast(subset,[ref[r['id']] for r in subset])))
    for name,tab in [('arm_summary',summary),('paired_contrasts',contr),('time_budget_replay',bud),('policy_routes',routed),('localization_reading',miss),('external_subgroups',strata)]:write_csv(RES/(name+'.csv'),tab)
    cn=sqlite3.connect(CACHE/'reads.sqlite')
    actual=[dict(reader=i,unique_roi_evaluations=n,sum_attributed_wall_seconds=sec,inference_batches=n if i.startswith('psm') else cn.execute('select count(*) from batches where reader=?',(i,)).fetchone()[0]) for i,n,sec in cn.execute('select reader,count(*),sum(secs) from reads group by reader')]
    write_csv(RES/'actual_reader_costs.csv',actual)
    with gzip.open(RES/'physical_reads.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow(('page','crop_px','reader','raw','confidence','wall_seconds'));w.writerows(cn.execute('select page,rect,reader,raw,conf,secs from reads order by page,rect,reader'))
    with gzip.open(RES/'neural_batches.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow(('reader','first_crop','n','wall_seconds'));w.writerows(cn.execute('select reader,batch_id,examples,seconds from batches order by reader,batch_id'))
    cn.close()
    from pipeline_cost import main as time_frozen_processing
    time_frozen_processing()
if __name__=='__main__':main()
