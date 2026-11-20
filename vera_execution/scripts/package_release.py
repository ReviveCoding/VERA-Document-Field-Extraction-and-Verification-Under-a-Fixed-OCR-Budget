"""Create the reproducible experiment bundle, excluding images and public base-model weights."""
import hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];home=ROOT.parent;out=home/'outputs'
def main():
    items={}
    def add(p,name=None):items[name or str(p.relative_to(home))]=p
    for folder in ['results','logs','scripts','protocol','pilot_rerun']:
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc' and p.name not in {'decode_configuration_check.jsonl'}:add(p)
    for p in [ROOT/'reproduce.py',ROOT/'README_KO.md',home/'upload'/'VERA_Research_Design_and_Executed_Pilots.zip']:add(p)
    add(home/'vera_session'/'render_report.py')
    for kind in ('model','doc'):add(home/'vera_session'/'inputs'/kind/'source_files.json')
    for n in ('VERA_Internal_Experiments_and_20_Loops_KO','VERA_Final_Design_and_Measured_Results_KO','VERA_Final_Experiment_Protocol_KO'):
        add(out/(n+'.md'),'reports/'+n+'.md')
    man={k:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for k,p in sorted(items.items())}
    tmp=out/'VERA_Final_Experiment_Reproduction.tmp'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for k,p in sorted(items.items()):z.write(p,k)
        z.writestr('MANIFEST_SHA256.json',json.dumps(man,indent=2))
    p=out/'VERA_Final_Experiment_Reproduction.zip';tmp.replace(p)
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        for k,v in man.items():assert hashlib.sha256(z.read(k)).hexdigest()==v['sha256']
    print(len(man),p.stat().st_size)
if __name__=='__main__':main()
