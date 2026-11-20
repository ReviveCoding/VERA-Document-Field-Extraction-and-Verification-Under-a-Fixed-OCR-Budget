import json,platform,subprocess,sys,hashlib
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path
root=Path(__file__).resolve().parents[1]
pkgs={}
for n in ['torch','torchvision','transformers','safetensors','tokenizers','numpy','scipy','scikit-learn','pandas','Pillow','PyMuPDF','sentencepiece','huggingface-hub','joblib']:
    try:pkgs[n]=version(n)
    except PackageNotFoundError:pass
data=dict(python=platform.python_version(),platform=platform.platform(),packages=pkgs,tesseract=subprocess.check_output(['tesseract','--version'],text=True).splitlines()[:3],device='CPU',primary_training_seed=31,tesseract_page='English PSM3, native scale',tesseract_region='English PSM7 or PSM6, Lanczos x3',trocr='official small-printed BF16, greedy, KV cache, max 64 new tokens',geolayoutlm='official FL linking fine-tune; BF16, FP32 CPU LayerNorm and ROIAlign, true page raster plus PSM3 words/groups')
(request:=root/'results/runtime.json').write_text(json.dumps(data,indent=2))
