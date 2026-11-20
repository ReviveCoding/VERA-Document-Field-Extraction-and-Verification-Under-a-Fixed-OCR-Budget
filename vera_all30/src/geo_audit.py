"""Audit the genuine relation logit selections per page and the declared checkpoint IDs."""
import csv,gzip,json,collections,math
from pathlib import Path
home=Path(__file__).resolve().parents[1];cache=home/'cache';res=home/'results'
def main():
    data=[]
    for name in ('funsd','external'):data.extend(json.loads((res/(name+'_manifest.json')).read_text()))
    need=collections.defaultdict(set)
    for q in data:
        if q['split']!='fit':need[q['page']].add(q['id'])
    rows=[];nblank=0
    for p,ids in sorted(need.items()):
        with gzip.open(cache/'geo'/(p+'.json.gz'),'rt') as f:d=json.load(f)
        assert set(d['results'])==ids
        values=[]
        for key,k in d['results'].items():
            assert (len(k)==2 if d['blocks'] else len(k)==0)
            for pred in k:
                if pred.get('empty'):nblank+=1;continue
                assert all(math.isfinite(x) and 0<=x<=1 for x in pred['b']) and math.isfinite(pred['score']) and pred['score'] not in (-100.,-99.)
                values.append(pred['score'])
        t=d.get('phase_times',{})
        rows.append(dict(page=p,fields=len(ids),blocks=d['blocks'],forward_windows=d.get('windows',''),total_seconds=d['seconds'],text_seconds=t.get('text',''),image_seconds=t.get('image',''),refinement_seconds=t.get('refinement',''),bbox_seconds_within_text=t.get('bbox',''),position_projection='chunked' if t.get('bbox',0)>0 else 'official_dense',min_selected_logit=min(values,default=''),max_selected_logit=max(values,default='')))
    with (res/'geo_page_inference.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    assert len(rows)==166 and sum(x['fields'] for x in rows)==927
    info={'pages':len(rows),'fields':sum(x['fields'] for x in rows),'empty_selections_across_two_anchor_modes':nblank,'actual_page_seconds':sum(x['total_seconds'] for x in rows),'checkpoint':json.loads((home/'assets/geo_digests.json').read_text())}
    (res/'geo_execution.json').write_text(json.dumps(info,indent=2));print(info)
if __name__=='__main__':main()
