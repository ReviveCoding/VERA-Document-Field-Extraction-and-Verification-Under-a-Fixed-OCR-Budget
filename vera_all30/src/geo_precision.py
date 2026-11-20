from pathlib import Path
import sys,torch
a=Path(__file__).resolve().parents[1]/'assets';out=a/'geo_bf16';out.mkdir(exist_ok=True);i=int(sys.argv[1]);groups=8
v=torch.load(a/'geo.pt',weights_only=True,mmap=True,map_location='cpu')
sd={k:(x.to(torch.bfloat16) if torch.is_floating_point(x) else x) for j,(k,x) in enumerate(v.items()) if j%groups==i and k.startswith('net.')}
target=out/(str(i)+'.pt')
torch.save(sd,str(target)+'.part');Path(str(target)+'.part').replace(target)
