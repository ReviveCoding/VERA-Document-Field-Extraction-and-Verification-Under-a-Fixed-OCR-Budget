from pathlib import Path
import os,sys,time,subprocess
root=Path(__file__).resolve().parents[1]
while True:
    free=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
    if free>=1850*1024 and (root/'results/paired_reconstructed.joblib').exists():break
    time.sleep(5)
env={**os.environ,'VERA_THREADS':'2'}
start=time.perf_counter()
for script,args in [('ctc.py',[]),('neural_reads.py',['ctc'])]:
    subprocess.run(['bash',str(root/'run_python.sh'),str(root/'src'/script),*args],env=env,check=True)
(root/'results/ctc_wall_seconds.txt').write_text(str(time.perf_counter()-start))
