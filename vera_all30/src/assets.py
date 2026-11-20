from pathlib import Path
import concurrent.futures,hashlib,json,os,time,urllib.parse,urllib.request
A=Path(__file__).resolve().parents[1]/'assets'
def fetch(url,path,expected=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and (expected is None or path.stat().st_size==expected):return
    tmp=path.with_suffix(path.suffix+'.partial')
    for step in range(4):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'VERA-research','Accept':'application/octet-stream'})
            with urllib.request.urlopen(req,timeout=90) as f,open(tmp,'wb') as out:
                while True:
                    b=f.read(2**20)
                    if not b:break
                    out.write(b)
            if expected and tmp.stat().st_size!=expected:raise IOError(f'{tmp.stat().st_size}/{expected}')
            tmp.replace(path);return
        except Exception:
            if step==3:raise
            time.sleep(1+step)
def main():
    g=json.loads((A/'geo_meta.json').read_text())['assets'][1]
    s=json.loads((A/'src_meta.json').read_text());t=json.loads((A/'trocr_meta.json').read_text())
    prefix='DocumentUnderstanding/GeoLayoutLM/'
    def geo():
        try:fetch(g['browser_download_url'],A/'geo.pt',g['size'])
        except Exception:fetch(g['url'],A/'geo.pt',g['size'])
        print('GeoLayoutLM checkpoint ready',flush=True)
    def sources():
        files=[p for p in s['tree'] if p['path'].startswith(prefix) and p['type']=='blob' and '/fig/' not in p['path']]
        def one(p):fetch('https://raw.githubusercontent.com/AlibabaResearch/AdvancedLiterateMachinery/'+s['sha']+'/'+urllib.parse.quote(p['path']),A/'geo_src'/p['path'][len(prefix):],p['size'])
        with concurrent.futures.ThreadPoolExecutor(6) as e:list(e.map(one,files))
        fetch('https://huggingface.co/bert-base-uncased/resolve/main/vocab.txt',A/'geo_src'/'vocab.txt')
        print('GeoLayoutLM source ready',flush=True)
    def trocr():
        def one(rec):
            name=rec['rfilename']
            if name in ['.gitattributes','README.md','pytorch_model.bin']:return
            fetch('https://huggingface.co/microsoft/trocr-small-printed/resolve/'+t['sha']+'/'+name,A/'trocr'/name)
        with concurrent.futures.ThreadPoolExecutor(4) as e:list(e.map(one,t['siblings']))
        print('TrOCR ready',flush=True)
    with concurrent.futures.ThreadPoolExecutor(3) as e:
        fs=[e.submit(fn) for fn in (geo,sources,trocr)]
        for f in concurrent.futures.as_completed(fs):
            try:f.result()
            except Exception as e:print('download error',repr(e),flush=True)
if __name__=='__main__':main()
