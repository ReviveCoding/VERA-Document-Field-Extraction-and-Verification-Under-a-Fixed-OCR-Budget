from pathlib import Path
import csv,json,gzip,sqlite3,collections,re
home=Path(__file__).resolve().parents[1];res=home/'results';cache=home/'cache';logs=home/'logs'
def main():
    c=sqlite3.connect(cache/'reads.sqlite')
    expected={}
    for k in ['region_pre','menu_base','menu_pair','historic','menu_geo_funsd','menu_geo']:
        text=(logs/(k+'.log')).read_text()
        measured=re.findall(r'physical completed (\d+)',text);sizes=re.findall(r'reads \d+ / (\d+)',text)
        expected[k]=int(measured[-1]) if measured else int(sizes[-1]) if sizes else 0
    c.row_factory=sqlite3.Row
    attempts=c.execute("select * from trials order by ordinal").fetchall()
    with gzip.open(res/'physical_attempts.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow(attempts[0].keys());w.writerows(attempts)
    full={}
    for p in (cache/'pages').glob('*.json.gz'):
        with gzip.open(p,'rt') as f:pg=json.load(f)
        if not pg['qs']:continue
        full[pg['page']]=[pg['page'],pg['source'],pg['scan_seconds'],'historical' if pg['scan_seconds'] is None else 'ocr-time-recorded',','.join(sorted({q['split'] for q in pg['qs']}))]
    legacy=home.parent/'vera_next/results/external_ocr_timing.jsonl'
    for r in map(json.loads,legacy.read_text().splitlines()):
        if r['page'] in full and full[r['page']][2] is None:full[r['page']][2]=r['seconds']
    with (res/'page_ocr_times.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['page','corpus','seconds','cache_origin','splits']);w.writerows(full.values())
    with gzip.open(res/'neural_batch_members.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow(['reader','batch_id','page','rect','whole_batch_seconds','batch_size'])
        for m in ['ctc','trocr']:
            arr=sorted([(r['page'],tuple(map(int,r['rect'].split(','))),r['secs']) for r in c.execute('select * from reads where reader=?',(m,))]);idx={(p,','.join(map(str,rect))):j for j,(p,rect,sec) in enumerate(arr)}
            hit=set()
            for b in c.execute('select * from batches where reader=?',(m,)):
                p,rr=b['batch_id'].split(':',1);j=idx[p,rr];batch=arr[j:j+b['examples']]
                assert abs(sum(t for _,_,t in batch)-b['seconds'])<1e-5
                for p,rec,t in batch:
                    assert (p,rec) not in hit;hit.add((p,rec));w.writerow([m,b['batch_id'],p,','.join(map(str,rec)),b['seconds'],b['examples']])
            assert len(hit)==len(arr)
    nt=sum(a['reader'].startswith('psm') for a in attempts);nk=c.execute("select count(*) from reads where reader like 'psm%'").fetchone()[0]
    total=sum(expected.values());assert total>=nt>=nk,(total,nt,nk,expected)
    counts=dict(physical_tesseract_evaluation_calls=total,unique_tesseract_regions=nk,repeated_eval_calls=total-nk,individual_attempts_with_times=nt,prefix_duplicate_times_unavailable=total-nt,measured_roi_seconds_with_available_timings=sum(a['secs'] for a in attempts if a['reader'].startswith('psm')),workers=expected,page_scans_underlying=len(full),previously_recorded_page_times=sum(v[3]=='historical' for v in full.values()))
    (res/'physical_counts.json').write_text(json.dumps(counts,indent=2));print(counts)
if __name__=='__main__':main()
