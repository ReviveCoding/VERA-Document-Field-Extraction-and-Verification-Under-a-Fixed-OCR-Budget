"""Resume partial generations idempotently and retry individual killed workers."""
from pathlib import Path
import os,sys,time,subprocess
HERE=Path(__file__).resolve().parents[1]
def count(file):
    return sum(1 for _ in file.open()) if file.exists() else 0
for spec in sys.argv[1:]:
    sp,arm,n=spec.split(':');n=int(n);f=HERE/sp/'results'/('pred_'+arm+'.jsonl')
    for attempt in range(8):
        if count(f)==n:break
        with (HERE/'logs'/(sp+'_'+arm+'.log')).open('a',buffering=1) as out:
            proc=subprocess.run([sys.executable,'-u',str(HERE/'src/inference.py'),sp,arm],stdout=out,stderr=subprocess.STDOUT)
        if proc.returncode not in (0,-9,-15,137,143):raise RuntimeError((sp,arm,proc.returncode))
    assert count(f)==n,(sp,arm,count(f),n)
