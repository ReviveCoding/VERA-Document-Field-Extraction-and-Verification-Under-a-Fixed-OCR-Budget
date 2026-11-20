"""Run the official linking checkpoint in bounded-memory page groups until all declared pages exist."""
import json,os,time,subprocess,sys
from pathlib import Path
home=Path(__file__).resolve().parents[1];cache=home/'cache';res=home/'results'
manifest=json.loads((res/'funsd_manifest.json').read_text())+json.loads((res/'external_manifest.json').read_text())
goal={q['page'] for q in manifest if q['split']!='fit'}
def done():return {p.name.removesuffix('.json.gz') for p in (cache/'geo').glob('*.json.gz')}
def run():
    failures=0
    while remaining:=goal-done():
        before=len(remaining)
        env={**os.environ,'VERA_THREADS':'3' if failures==0 else '1','VERA_GEO_PAGES_PER_LOAD':'4' if not failures else '1','MALLOC_ARENA_MAX':'2','ONEDNN_PRIMITIVE_CACHE_CAPACITY':'5','DNNL_PRIMITIVE_CACHE_CAPACITY':'5'}
        verify_file=res/'geo_chunk_check.json'
        needs_check=not verify_file.exists() or 'pos_max_abs' not in json.loads(verify_file.read_text())
        command=['bash',str(home/'run_python.sh'),str(home/'src/geo.py')]+(['--verify'] if needs_check else [])
        cp=subprocess.run(command,env=env)
        after=len(goal-done())
        if after==before:
            failures+=1
            if failures>=3:raise RuntimeError(f'official model could not produce {min(remaining)} after three bounded-memory attempts, last exit {cp.returncode}')
            time.sleep(3)
        else:failures=0
if __name__=='__main__':run()
