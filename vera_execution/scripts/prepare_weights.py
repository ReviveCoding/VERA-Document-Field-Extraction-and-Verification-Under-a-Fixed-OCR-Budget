"""Re-map frozen text weights without numerical conversion; the vision bridge is saved separately."""
import json,struct,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; source=ROOT.parent/'vera_session'/'inputs'/'model';dest=ROOT/'data'/'text_model';dest.mkdir(exist_ok=True)
def main():
    if (dest/'model.safetensors').is_file():return
    cfg=json.loads((source/'config.json').read_text())['text_config'];cfg['architectures']=['LlamaForCausalLM']
    (dest/'config.json').write_text(json.dumps(cfg));(dest/'generation_config.json').write_text((source/'generation_config.json').read_text())
    with (source/'model.safetensors').open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(n));start=8+n
        out={'__metadata__':{'format':'pt'}};pieces=[];off=0
        for name,z in header.items():
            if name=='lm_head.weight':nn=name
            elif name.startswith('model.text_model.'):nn='model.'+name.removeprefix('model.text_model.')
            else:continue
            b,e=z['data_offsets'];out[nn]={**z,'data_offsets':[off,off+e-b]};off+=e-b;pieces.append((b,e))
        hh=json.dumps(out,separators=(',',':')).encode();hh+=b' '*((-len(hh))%8)
        target=dest/'temp.safetensors'
        with target.open('wb') as w:
            w.write(struct.pack('<Q',len(hh)));w.write(hh)
            for b,e in pieces:
                f.seek(start+b);k=e-b
                while k:
                    v=f.read(min(k,1024*1024));assert v;w.write(v);k-=len(v)
        target.rename(dest/'model.safetensors')
    print('copied unchanged text tensors',len(pieces),off,flush=True)
if __name__=='__main__':main()
