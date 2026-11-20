"""Build and independently verify a self-contained record of this experiment cycle."""
import hashlib,json,shutil,sys,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parent;DEST=ROOT/'outputs/vera_next_67eba857'
pack=DEST/'VERA_Followup_Reproducible_Experiments.zip'
files={}
def add(name,p):
    assert name not in files and p.is_file();files[name]=p
add('baseline/VERA_Final_Experiment_Reproduction.zip',HERE/'base/VERA_Final_Experiment_Reproduction.zip')
add('README_KO.md',HERE/'README_KO.md')
for p in sorted((HERE/'src').glob('*')):
    if p.suffix in ['.py','.mjs'] and p.name not in ['resume.py','package.py']:add('vera_next/src/'+p.name,p)
for p in sorted((HERE/'protocol').glob('*')):
    if p.is_file():add('vera_next/protocol/'+p.name,p)
for p in sorted((HERE/'results').glob('*')):
    if p.is_file() and not p.name.startswith(('contexts_','evidence_dev','evidence_cal','evidence_test','evidence_external','evidence_annotated')):add('vera_next/results/'+p.name,p)
for sp in ['dev','cal','test','external']:
    for p in sorted((HERE/sp/'results').glob('*.jsonl')):
        add('vera_next/'+sp+'/results/'+p.name,p)
for typ in ['doc','model']:
    p=ROOT/'vera_session/inputs'/typ/'source_files.json';add('assets/'+typ+'_files.json',p)
for p in sorted(DEST.glob('*.md')):add('reports/'+p.name,p)
sha=lambda b:hashlib.sha256(b).hexdigest()
manifest=''.join(sha(p.read_bytes())+'  '+n+'\n' for n,p in sorted(files.items()))
with zipfile.ZipFile(pack,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
    for n,p in sorted(files.items()):z.write(p,n)
    z.writestr('SHA256SUMS.txt',manifest)
with zipfile.ZipFile(pack) as z:
    assert z.testzip() is None
    for line in z.read('SHA256SUMS.txt').decode().splitlines():
        h,n=line.split('  ',1);assert sha(z.read(n))==h
    assert len(set(z.namelist()))==len(z.namelist())
print('zip',len(files),pack.stat().st_size,sha(pack.read_bytes()))
