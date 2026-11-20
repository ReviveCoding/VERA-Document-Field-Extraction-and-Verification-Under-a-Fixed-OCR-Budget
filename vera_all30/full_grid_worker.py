from pathlib import Path
import json,time,subprocess,os,fcntl,datetime
root=Path(__file__).resolve().parent;res=root/'results';c=root/'cache';logs=root/'logs'
with (c/'full_grid_worker.lock').open('w') as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit(0)
    if (res/'joint_full_grid_done.json').exists():raise SystemExit(0)
    (res/'joint_full_grid_protocol.json').write_text(json.dumps(dict(fixed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),positions=['02','15'],readers=['PSM7','PSM6','CTC','TrOCR'],gate_fields=60,selection_fields=58,original_30_transfer_untouched=True),indent=2))
    while not (res/'verified_original.json').exists() or len((res/'verified_original.json').read_text())<40:time.sleep(4)
    for name,args in [('neural_reads.py',['trocr15']),('full_grid.py',[])]:
        with (logs/'grid_extra.log').open('a') as out:subprocess.run(['bash',str(root/'run_python.sh'),str(root/'src'/name),*args],env={**os.environ,'VERA_THREADS':'2','MALLOC_ARENA_MAX':'2'},stdout=out,stderr=subprocess.STDOUT,check=True)
