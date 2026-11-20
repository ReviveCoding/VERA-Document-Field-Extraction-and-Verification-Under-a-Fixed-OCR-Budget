"""Serial execution of the three readers/model stages with resumable per-page or per-batch writes."""
import fcntl,json,os,subprocess,sys,time
from pathlib import Path
home=Path(__file__).resolve().parent;cache=home/'cache';res=home/'results';logs=home/'logs'
def run(script,args,log,threads):
    start=time.perf_counter()
    with (logs/log).open('a') as out:
        cp=subprocess.run(['bash',str(home/'run_python.sh'),str(home/'src'/script),*args],env={**os.environ,'VERA_THREADS':str(threads),'MALLOC_ARENA_MAX':'2'},stdout=out,stderr=subprocess.STDOUT)
    with (logs/'model_attempts.jsonl').open('a') as f:f.write(json.dumps(dict(task=script,args=args,code=cp.returncode,measured_wall_seconds=time.perf_counter()-start))+'\n')
    return cp.returncode
def main():
    with (cache/'serial_models.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        h=cache/'geo_serial_hold.json'
        if h.exists():
            while not (cache/'release_geo_hold').exists():time.sleep(2)
            p=cache/'geo_groups'/json.loads(h.read_text());held=p.with_suffix('.gz.held')
            if held.exists():held.replace(p)
            h.unlink()
        for script,args,log,threads in [
            ('neural_reads.py',['trocr'],'trocr_serial.log',2),
            ('ctc.py',[],'ctc_serial.log',2),
            ('neural_reads.py',['ctc'],'ctc_infer.log',2),
            ('geo.py',[],'geo_final.log',4)]:
            ok=False
            for j in range(2):
                if run(script,args,log,threads)==0:ok=True;break
                time.sleep(3)
            if not ok:print('stage failed',script,args,flush=True)
if __name__=='__main__':main()
