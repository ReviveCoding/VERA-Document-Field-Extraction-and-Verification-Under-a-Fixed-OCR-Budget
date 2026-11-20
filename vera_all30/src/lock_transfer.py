"""Select on the sealed 58-question development split before scoring the external Geo outputs."""
from pathlib import Path
from collections import defaultdict
import csv,json,gzip,hashlib,sqlite3,datetime,time
home=Path(__file__).resolve().parents[1];res=home/'results';cache=home/'cache';log=home/'logs/menu_geo_funsd.log'
def norm(s):return ' '.join(s.lower().split())
def main():
    while not log.exists() or not log.read_text().strip().endswith('geo_funsd 640'):time.sleep(3)
    manifest=json.loads((res/'funsd_manifest.json').read_text());sel={q['id']:q for q in manifest if q['split']=='select'}
    assert len(sel)==58 and all('vrdu_' not in q['page'] for q in sel.values())
    cfg=json.loads((res/'policy_before_geo.json').read_text());deploy=cfg['selection_candidates'];cnt={k:0 for k in deploy}
    seen=set()
    for l in gzip.open(res/'field_records_before_geo.jsonl.gz','rt'):
        x=json.loads(l)
        if x['id'] in sel and x['arm'] in cnt:cnt[x['arm']]+=x['em'];seen.add((x['id'],x['arm']))
    assert len(seen)==(len(deploy)-1)*len(sel)
    menus=json.load(gzip.open(cache/'menu_geo_funsd.json.gz','rt'));cn=sqlite3.connect(cache/'reads.sqlite');per={'040':0,'041':0}
    for i,q in sel.items():
        for mode in per:
            a=menus[i][mode];r=cn.execute("select raw,conf from reads where page=? and rect=? and reader='psm7'",(q['page'],','.join(map(str,a['rect'])))).fetchone()
            per[mode]+=int(norm(r[0] if r[0] and r[1]>=75 else a['base'])==norm(q['answer']))
    cn.close();geo=max(per,key=per.get);cnt['04']=per[geo];winner=max(deploy,key=cnt.get)
    locked={'selection_fields':len(sel),'selection_pages':len({q['page'] for q in sel.values()}),'selection_ids_sha256':hashlib.sha256('\n'.join(sorted(sel)).encode()).hexdigest(),'geo_development_correct':per,'geo_variant':geo,'deploy_development_correct':cnt,'transfer_policy':winner,'locked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'prior_test_exposure':True}
    (res/'transfer_lock.json').write_text(json.dumps(locked,indent=2))
    print(locked)
if __name__=='__main__':main()
