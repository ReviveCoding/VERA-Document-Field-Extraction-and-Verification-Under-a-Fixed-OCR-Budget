import gzip,json,zlib,base64,zipfile,os,hashlib
from argparse import ArgumentParser
from pathlib import Path
from tempfile import gettempdir

parser = ArgumentParser(description="Prepare the archived azure OCR transfer.")
parser.add_argument("--directory", type=Path, default=Path(gettempdir()))
workdir = parser.parse_args().directory

data=[];crcs={}
with zipfile.ZipFile(workdir / 'vera-public-funsd-azure.zip') as z:
 for info in z.infolist():
  if '/images/' in info.filename and info.filename.endswith('.png'): crcs[os.path.basename(info.filename)[:-4]]=info.CRC
 for fname in z.namelist():
  if '/annotations_azure_model__prebuilt_read/' not in fname or not fname.endswith('.json'):continue
  row=json.loads(z.read(fname));pg=row['pages'][0];W,H=pg['width'],pg['height']
  def item(t):
   po=t['polygon'];x=[p['x']/W for p in po];y=[p['y']/H for p in po];return [t['content'],*[round(v*10000) for v in [min(x),min(y),max(x),max(y)]]]
  id=os.path.basename(fname)[:-5];data.append(dict(id=id,crc=crcs.get(id),tokens=[item(t) for t in pg['words']],lines=[item(t) for t in pg['lines']]))
data.sort(key=lambda d:d['id']);raw=json.dumps(data,ensure_ascii=True,separators=(',',':')).encode('ascii');s=base64.b64encode(zlib.compress(raw,9)).decode('ascii');open(workdir / 'vera-public-azure-transfer.txt','w').write(s);print(len(data),len(raw),len(s),hashlib.sha256(raw).hexdigest())
