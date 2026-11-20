import collections,hashlib,io,json,math,pickle,struct,zipfile
from pathlib import Path
import numpy as np
AS=Path(__file__).resolve().parents[1]/'assets'
class Decode(pickle.Unpickler):
    def find_class(self,m,n):
        if (m,n)==('collections','OrderedDict'):return collections.OrderedDict
        if m=='torch' and n in ['FloatStorage','LongStorage']:return n
        if (m,n)==('torch._utils','_rebuild_tensor_v2'):return lambda storage,off,shape,stride,*rest:(storage,off,shape,stride)
        raise ValueError((m,n))
    def persistent_load(self,p):return p
def main():
    src=AS/'geo.pt';dst=AS/'geo_bf16.safetensors'
    with zipfile.ZipFile(src) as z:
        sd=Decode(io.BytesIO(z.read('archive/data.pkl'))).load();hdr={};offset=0
        for k,(storage,start,shape,stride) in sd.items():
            typ='BF16' if storage[1]=='FloatStorage' else 'I64';sz=math.prod(shape)*(2 if typ=='BF16' else 8)
            hdr[k]={'dtype':typ,'shape':list(shape),'data_offsets':[offset,offset+sz]};offset+=sz
            assert start==0 and math.prod(shape)==storage[-1],k
            exp=1
            for dim,st in reversed(list(zip(shape,stride))):assert st==exp or dim==1,(k,shape,stride);exp*=dim
        meta=json.dumps(hdr,separators=(',',':')).encode();meta+=b' '*((-len(meta))%8)
        with open(str(dst)+'.part','wb') as f:
            f.write(struct.pack('<Q',len(meta)));f.write(meta)
            for k,(storage,start,shape,stride) in sd.items():
                with z.open('archive/data/'+storage[2]) as h:
                    while block:=h.read(2**20):
                        if storage[1]=='FloatStorage':
                            bits=np.frombuffer(block,dtype='<u4');rounded=((bits+0x7fff+((bits>>16)&1))>>16).astype('<u2');f.write(rounded.tobytes())
                        else:f.write(block)
        assert Path(str(dst)+'.part').stat().st_size==8+len(meta)+offset;Path(str(dst)+'.part').replace(dst)
    hashfn=lambda file:hashlib.file_digest(open(file,'rb'),'sha256').hexdigest()
    print(hashfn(src),hashfn(dst),len(sd),flush=True)
    (AS/'geo_digests.json').write_text(json.dumps(dict(original=hashfn(src),bf16=hashfn(dst),keys=len(sd))))
if __name__=='__main__':main()
