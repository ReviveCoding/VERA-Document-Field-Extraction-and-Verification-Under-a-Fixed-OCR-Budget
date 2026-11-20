"""Restore all FUNSD raster inputs from the bundled original archive without network access."""
from pathlib import Path
import json,zipfile,shutil
home=Path(__file__).resolve().parents[1]
def main():
    pages={q['page'] for q in json.loads((home/'results/funsd_manifest.json').read_text())}
    dst=home/'cache/images';dst.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(home.parent/'vera_next/base/funsd.zip') as z:
        lookup={Path(p).stem:p for p in z.namelist() if '/images/' in p and p.endswith('.png')}
        for page in sorted(pages):
            target=dst/(page+'.png')
            if target.is_file():continue
            tmp=target.with_name(target.name+'.part')
            with z.open(lookup[page]) as src,tmp.open('wb') as out:shutil.copyfileobj(src,out)
            tmp.replace(target)
    print('FUNSD raster sources ready',len(pages))
if __name__=='__main__':main()
