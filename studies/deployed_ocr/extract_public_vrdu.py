import gzip,json,urllib.request,hashlib,zlib,base64
from argparse import ArgumentParser
from pathlib import Path
from tempfile import gettempdir

parser = ArgumentParser(description="Prepare the archived vrdu OCR transfer.")
parser.add_argument("--directory", type=Path, default=Path(gettempdir()))
workdir = parser.parse_args().directory

root='https://raw.githubusercontent.com/google-research-datasets/vrdu/main/'
paths=["ad-buy-form/few_shot-splits/DeepForm-unk_template-train_10-test_294-valid_100-SD_0.json","registration-form/few_shot-splits/FARA-lv3-unk_Amendment-train_10-test_300-valid_100-SD_0.json","registration-form/few_shot-splits/FARA-lv3-unk_Dissemination_Report-train_10-test_300-valid_100-SD_0.json","registration-form/few_shot-splits/FARA-lv3-unk_Short-Form-train_10-test_300-valid_100-SD_0.json"]
allowed=set(["registration_num","registrant_name","foreign_principle_name","file_date","signer_name","signer_title","advertiser","agency","contract_ID","property","gross_amount","product","TV_address","flight_from_date","flight_to_date"])
chosen={}; allrows=[]
for name in ['registration-form','ad-buy-form']:
 with gzip.open(workdir / ('vera-public-' + name + '.jsonl.gz'),'rt') as f: first=json.loads(f.readline())['filename']
 targets={}
 for p in paths:
  if not p.startswith(name):continue
  with urllib.request.urlopen(root+p) as sf: opts=json.load(sf)['test']
  eligible=[s for s in opts if s!=first and s not in targets]; eligible.sort(key=lambda s:hashlib.sha256(('vera-vrdu-raw-diagnostic-v1/'+s).encode()).hexdigest());n=12 if name=='registration-form' else 24
  for filename in eligible[:n]: targets[filename]=p.rsplit('/',1)[-1]
 with gzip.open(workdir / ('vera-public-' + name + '.jsonl.gz'),'rt') as gz:
  for line in gz:
   r=json.loads(line); fn=r['filename'];
   if fn not in targets:continue
   pg=r['ocr']['pages'][0]; source=r['ocr']['text']; tokens=[[t['text'],*[round(x*10000) for x in t['bbox'][1:]]] for t in pg['tokens'] if t.get('bbox') and t['text'].strip()]; lines=[[l.get('text',''.join(source[a:b] for a,b in l.get('segments',[]))),*[round(x*10000) for x in l['bbox'][1:]]] for l in pg['lines'] if l.get('bbox')]; forms=[]
   for k,vs in r['annotations']:
    if not isinstance(k,str) or k not in allowed or len(vs)!=1:continue
    z=vs[0]
    if isinstance(z,list) and len(z)>=2 and isinstance(z[0],str) and z[0].strip() and len(z[1])==5 and z[1][0]==0: forms.append([k,z[0],*[round(x*10000) for x in z[1][1:]]])
   allrows.append(dict(id=fn,family=name,split=targets[fn],tokens=tokens,lines=lines,fields=forms))
allrows.sort(key=lambda r:(r['family'],r['id']));json.dump(allrows,open(workdir / 'vera-public-vrdu-selected60.json','w'));print(len(allrows),sum(len(r['fields']) for r in allrows),len(json.dumps(allrows)))
