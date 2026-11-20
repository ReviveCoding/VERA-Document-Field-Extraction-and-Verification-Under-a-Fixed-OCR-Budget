"""Recompute result-table controls without model weights or package dependencies."""
import csv,hashlib,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];R=BASE/'results'
def rows(name):
    with (R / (name + ".csv")).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))
def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]
def unique(rr,key):return {r[key] for r in rr}
def loadmethods(rr):return {(r['split'],r['method'],r['id']):int(r['em']) for r in rr}
def main():
    sizes={'dev':190,'test':200,'cal':232,'external':93};keys=jsonl(R/'dataset_keys.jsonl');groups={s:{r['group'] for r in keys if r['split']==s} for s in ['fit',*sizes]}
    for s,g in groups.items():
        for t,h in groups.items():
            if s!=t:assert g.isdisjoint(h)
    assert [len(groups[k]) for k in ['fit','dev','cal','test','external']]==[118,59,59,62,47]
    assert len({r['id'] for r in keys})==len(keys)==1247
    for sp,n in sizes.items():
        ids={r['id'] for r in keys if r['split']==sp}
        assert len(ids)==n
        for arm in ['visual','legacy','ranked','copy']:
            raw=jsonl(BASE/sp/'results'/('pred_'+arm+'.jsonl'));assert unique(raw,'id')==ids and len(raw)==n
    ar=rows('answer_cases');dr=rows('deployment_cases');am=loadmethods(ar);dm=loadmethods(dr)
    for r in rows('paired_contrasts'):
        d=am if r['track']=='single_or_gate' else dm;sp=r['split'];ids=[v['id'] for v in keys if v['split']==sp]
        a=[d[sp,r['base'],i] for i in ids];b=[d[sp,r['target'],i] for i in ids]
        assert sum(a)==int(r['base_correct']) and sum(b)==int(r['new_correct'])
        assert sum(x<y for x,y in zip(a,b))==int(r['repair']) and sum(x>y for x,y in zip(a,b))==int(r['harm'])
    stage=rows('format_cases')
    for sp,counts in [('dev',[63,77,96]),('test',[72,85,98])]:
        for measure,num in zip([('visual','raw'),('visual','strip'),('incumbent','strip')],counts):
            assert sum(int(z['em']) for z in stage if z['split']==sp and (z['method'],z['format'])==measure)==num
    routes = defaultdict(list)
    for row in rows('routing_cases'):
        routes[row['split'], row['router'], row['budget']].append(row)
    for z in rows('routing_summary'):
        sub = routes[z['split'], z['router'], z['budget']]
        assert len(sub)==int(z['n']);assert sum(int(r['read']) for r in sub)==math.floor(len(sub)*float(z['budget']))
        assert sum(int(r['em']) for r in sub)==int(z['correct'])
    rcs=rows('risk_cases')
    for z in rows('risk_summary'):
        ss=[r for r in rcs if (r['split'],r['method'])==(z['split'],z['method']) and (z['cohort']=='all' or r['rep']=='1')]
        assert len(ss)==int(z['total']);sel=[r for r in ss if r['accept']=='1'];assert len(sel)==int(z['accepted']);assert sum(int(r['correct'])==0 for r in sel)==int(z['errors'])
        if z['cohort']=='source_reps':assert len(unique(ss,'group'))==len(ss)
        assert int(z['passes'])==int(z['split']=='cal' and z['cohort']=='source_reps' and float(z['upper'])<=.10)
    planner_summary = rows("planner_summary")
    planner_cases = defaultdict(list)
    for case in rows("planner_cases"):
        planner_cases[case["split"], case["method"]].append(case)
    sel=[r for r in planner_summary if r['method']=='three'];assert sum(int(i['n']) for i in sel)==416
    orig=jsonl(R/'code_hidden.jsonl');new=jsonl(R/'challenge_holdout.jsonl')
    assert len(orig)==320 and len(new)==96
    assert all(len(set(map(tuple,r['hidden64'])))==64 for r in orig+new)
    assert sum(r['old31_bank_overlap'] for r in orig)==0
    for z in planner_summary:
        a = planner_cases[z["split"], z["method"]]
        assert len(a)==int(z['n']);assert sum(int(v['correct']) for v in a)==int(z['correct'])
        assert all(int(v['executions'])>=int(v['planning']) for v in a)
    assert len(rows('ocr_repair_cases'))==93*11
    rx=rows('ocr_replication_cases')
    assert len(rx)==118*3 and len(unique(rx,'page'))==59
    res={v['page'] for v in rows('ocr_replication_pages')}
    ext={r['page'] for r in keys if r['split']=='external'}
    assert len(res)==60 and res.isdisjoint(ext)
    assert [int(next(r['correct'] for r in rows('ocr_replication_summary') if r['method']==m)) for m in ['x1','x2','roi_guard']]==[20,26,30]
    assert len(rows('location_cases'))==sum(int(z['n']) for z in rows('location_summary'))
    assert all(0<=float(z['iou'])<=1 and 0<=float(z['recall'])<=1 and 0<=float(z['precision'])<=1 for z in rows('location_cases'))
    px=json.loads((R/'pixel_overlap.json').read_text());assert px['exact_pages']==[] and px['funsd']==50
    # Verify immutable measurements on the delivered package. New sessions have different timestamps.
    manifest=BASE.parent/'SHA256SUMS.txt'
    if manifest.exists() and "--skip-manifest" not in sys.argv:
        for line in manifest.read_text().splitlines():
            expected,name=line.split('  ',1);file=BASE.parent/name
            assert hashlib.sha256(file.read_bytes()).hexdigest()==expected,name
    result=dict(unique_scored_questions=sum(sizes.values()),verified_generations=4*sum(sizes.values()),new_generations=2080,reused=780,separate_ocr_questions=118,separate_ocr_sources=59,code_tasks=416,distinct_hidden_inputs_per_task=64,paired_comparisons=len(rows('paired_contrasts')),same_budget_comparisons=len(rows('routing_summary')),cal_source_reps=59,external_source_pages=47,exact_bitmap_overlap=0)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
