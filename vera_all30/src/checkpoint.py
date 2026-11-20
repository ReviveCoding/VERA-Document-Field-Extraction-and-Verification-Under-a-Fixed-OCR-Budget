from pathlib import Path
import json,gzip,zipfile,hashlib,sqlite3,tempfile
home=Path(__file__).resolve().parents[1];root=home.parent;out=root/'outputs/vera_resumed';cache=home/'cache';res=home/'results'
def main():
    target=out/'VERA_Original_Resume_Checkpoint.zip';temp=target.with_suffix('.part')
    with tempfile.TemporaryDirectory() as tmp:
        dump=Path(tmp)/'reads.sqlite';a=sqlite3.connect(cache/'reads.sqlite',timeout=45);b=sqlite3.connect(dump);a.backup(b);n=b.execute('select count(*) from reads').fetchone()[0];a.close();b.close()
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for folder in [home/'src',res,cache/'pages',cache/'geo',cache/'paired_fit']:
                for p in sorted(folder.glob('*')):
                    if p.is_file() and not p.name.endswith(('.part','.partial')):z.write(p,p.relative_to(root))
            for p in list(home.glob('*.py'))+[home/'run_python.sh',home/'ACTIVE_STATE.txt']+list(cache.glob('*.json.gz'))+list(cache.glob('*.joblib'))+list((home/'assets').glob('*meta.json'))+[home/'assets/geo_digests.json']:
                if p.is_file():z.write(p,p.relative_to(root))
            for p in (root/'vera_next'/'src').glob('*.py'):z.write(p,p.relative_to(root))
            for p in (root/'vera_execution'/'scripts').glob('*.py'):z.write(p,p.relative_to(root))
            z.write(dump,'vera_all30/cache/reads.sqlite')
            z.writestr('CHECKPOINT.json',json.dumps({'physical_reads':n,'geo_pages':len(list((cache/'geo').glob('*.gz'))),'funsd_eval':522,'external_eval':287,'supplemental_original_zip_sha256':'c52464a6c053dacb562a05bbbd83341efb60c8557fd53eb6a32e3cd6e5c5cd0e','completed_results_only':True},indent=2))
    temp.replace(target)
    print(target,target.stat().st_size)
if __name__=='__main__':main()
