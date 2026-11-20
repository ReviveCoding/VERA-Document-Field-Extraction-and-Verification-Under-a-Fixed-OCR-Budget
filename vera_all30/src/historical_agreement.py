from pathlib import Path
import csv,json,gzip
root=Path(__file__).resolve().parents[2];res=root/'vera_all30/results'
def norm(s):return ' '.join(s.lower().split())
def main():
    with (root/'vera_next/results/ocr_repair_cases.csv').open() as f:
        prior={r['id']:r for r in csv.DictReader(f) if r['method']=='pred_roi7_guard'}
    again={r['id']:r for r in json.load(gzip.open(res/'historical_fullfit_records.json.gz','rt')) if r['split']=='original' and r['arm']=='historical_01'}
    fixed={r['id']:r for r in map(json.loads,gzip.open(res/'locator_fields_in_progress.jsonl.gz','rt')) if r['split']=='original' and r['arm']=='01'}
    assert set(prior)==set(again)==set(fixed) and len(prior)==93
    rows=[]
    for i in sorted(prior):
        x,y,z=prior[i],again[i],fixed[i]
        rows.append(dict(id=i,page=z['page'],reference=z['truth'],original_answer=x['answer'],legacy_refit_answer=y['prediction'],page_disjoint_answer=z['prediction'],original_em=int(x['em']),legacy_refit_em=y['exact'],page_disjoint_em=z['exact'],same_legacy_refit_text=int(norm(x['answer'])==norm(y['prediction'])),same_page_disjoint_text=int(norm(x['answer'])==norm(z['prediction']))))
    with gzip.open(res/'historical_93_item_agreement.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    ans=dict(n=len(rows),whole_train_refit_same_answer=sum(r['same_legacy_refit_text'] for r in rows),whole_train_refit_same_exact=sum(r['original_em']==r['legacy_refit_em'] for r in rows),page_disjoint_same_answer=sum(r['same_page_disjoint_text'] for r in rows),page_disjoint_same_exact=sum(r['original_em']==r['page_disjoint_em'] for r in rows))
    (res/'historical_93_agreement.json').write_text(json.dumps(ans,indent=2));print(ans)
if __name__=='__main__':main()
