import json,gzip
from pathlib import Path
import numpy as np
from PIL import Image
HOME30=Path(__file__).resolve().parents[1]
CACHE=HOME30/'cache';RES=HOME30/'results'
def jread(p):return json.loads(p.read_text())
def jwrite(p,data):p.write_text(json.dumps(data))
def readpage(p):
    with gzip.open(CACHE/'pages'/(p+'.json.gz'),'rt') as f:return json.load(f)
def img(p):return Image.open(CACHE/'images'/(p+'.png')).convert('L')
import random,string,torch
from torch import nn
from PIL import ImageDraw,ImageFont
ALPH=''.join(chr(k) for k in range(32,127))
def tensor(im):
    im=im.convert('L');w=max(3,min(176,round(im.width*26/max(1,im.height))))
    a=np.zeros((28,180),dtype=np.uint8);a[1:27,1:1+w]=255-np.array(im.resize((w,26),Image.Resampling.BILINEAR));return a
class Reader(nn.Module):
    def __init__(self):
        super().__init__();self.cnn=nn.Sequential(nn.Conv2d(1,24,3,padding=1),nn.BatchNorm2d(24),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(24,48,3,padding=1),nn.BatchNorm2d(48),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(48,64,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((1,45)))
        self.lstm=nn.LSTM(64,64,bidirectional=True,batch_first=True);self.out=nn.Linear(128,len(ALPH)+1)
    def forward(self,x):
        f=self.cnn(x).squeeze(2).transpose(1,2);return self.out(self.lstm(f)[0])
def encode(s):return [ALPH.index(c)+1 for c in s]
def decode(logits):
    a=logits.softmax(-1);score,sym=a.max(-1);out=[]
    for seq,probs in zip(sym.tolist(),score.tolist()):
        last=None;letters=[];cs=[]
        for k,c in zip(seq,probs):
            if k and k!=last:letters.append(ALPH[k-1]);cs.append(c)
            last=k
        out.append((''.join(letters).strip(),100*float(np.mean(cs)) if cs else 0.))
    return out
def main():
    torch.set_num_threads(2);torch.manual_seed(31);rng=random.Random(31)
    if (RES/'ctc.pt').exists() and (RES/'ctc_fit.json').exists():return
    fqs=[q for q in jread(RES/'funsd_manifest.json') if q['split']=='fit'];word=[];field=[]
    for page in sorted({q['page'] for q in fqs}):
        pg=readpage(page)
        for e in pg['form']:
            for obj,store in [(e,field)]+[(v,word) for v in e['words']]:
                text=obj['text'].strip();box=obj['box']
                if not 1<=len(text)<=32 or any(ch not in ALPH for ch in text) or box[0]>=box[2] or box[1]>=box[3]:continue
                store.append((page,box,text))
    rng.shuffle(word);rng.shuffle(field);real=word[:4800]+field[:1600];n_real=len(real);n_synthetic=1600;n_total=n_real+n_synthetic
    del field,word
    array=np.empty((n_total,28,180),dtype=np.uint8);targets=[None]*n_total
    # Filling pre-chosen array indices grouped by source image leaves the seed and training order unchanged.
    groups={}
    for i,(page,box,text) in enumerate(real):groups.setdefault(page,[]).append((i,box,text))
    for page,entries in groups.items():
        image=img(page)
        for i,box,text in entries:array[i]=tensor(image.crop(box));targets[i]=encode(text)
    fonts=[p for p in Path('/usr/share/fonts').rglob('*.ttf') if any(x in p.name for x in ('DejaVu','Liberation'))]
    jwrite(RES/'ctc_font_names.json',[str(p) for p in fonts])
    for i in range(n_synthetic):
        text=rng.choice(real)[2] if i%3 else ''.join(rng.choices(string.digits+'-./',k=rng.randint(3,13)))
        ft=ImageFont.truetype(str(rng.choice(fonts)),rng.randrange(18,30));box=ft.getbbox(text);im=Image.new('L',(max(5,box[2]-box[0]+6),max(8,box[3]-box[1]+6)),255)
        ImageDraw.Draw(im).text((3-box[0],3-box[1]),text,font=ft,fill=rng.randrange(0,70));array[n_real+i]=tensor(im);targets[n_real+i]=encode(text)
    features=torch.from_numpy(array);del real,groups,array
    model=Reader();optim=torch.optim.AdamW(model.parameters(),lr=.002);lossfn=nn.CTCLoss(blank=0,zero_infinity=True);history=[]
    last=CACHE/'ctc_resume.pt'
    if last.exists():
        saved=torch.load(last,weights_only=False,map_location='cpu');model.load_state_dict(saved['model']);optim.load_state_dict(saved['opt']);history=saved['history'];rng.setstate(saved['rng']);torch.set_rng_state(saved['torch_rng'])
    for ep in range(len(history),22):
        idx=rng.sample(range(n_total),min(2200,n_total));tot=0.
        for i in range(0,len(idx),24):
            batch=idx[i:i+24];x=features[batch].float().unsqueeze(1)/255.;log=model(x).log_softmax(-1).transpose(0,1)
            lengths=torch.tensor([len(targets[j]) for j in batch]);y=torch.tensor([i for j in batch for i in targets[j]])
            loss=lossfn(log,y,torch.full((len(batch),),log.shape[0]),lengths);optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optim.step();tot+=loss.item()*len(batch)
        history.append(tot/len(idx))
        if ep in [13,18]:
            for g in optim.param_groups:g['lr']*=.45
        torch.save(dict(model=model.state_dict(),opt=optim.state_dict(),history=history,rng=rng.getstate(),torch_rng=torch.get_rng_state()),str(last)+'.part');Path(str(last)+'.part').replace(last)
        print(ep+1,round(history[-1],4),flush=True)
    torch.save(model.state_dict(),RES/'ctc.pt');jwrite(RES/'ctc_fit.json',dict(train_pages=len({q['page'] for q in fqs}),real=n_real,synthetic=n_synthetic,epochs=len(history),loss=history))
if __name__=='__main__':main()
