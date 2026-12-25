"""Run VERA field rankers, box offsets and the CTC reader on CPU."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent / "vera_all30" / "src"))
from ctc import Reader, decode, tensor as crop_tensor

RANKERS = (6, 7, 8, 9, 10, 16, 17, 18)


class Ranker(nn.Module):
    """Inference path from vera_all30/src/learn.py, without the data pipeline."""
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.proj = nn.Sequential(nn.Linear(24, 40), nn.LayerNorm(40), nn.SiLU())
        self.cell = nn.LSTMCell(9, 24) if arm in (17, 18) else None
        self.static = nn.Linear(9, 24)
        self.state = nn.Linear(24, 4)
        self.gate = nn.Linear(13, 1)
        self.out = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, seq):
        if self.cell is None:
            h = torch.tanh(self.static(seq.mean(1)))
        else:
            h = torch.zeros(len(x), 24)
            c = torch.zeros_like(h)
            for t, z in enumerate(seq.unbind(1)):
                hh, cc = self.cell(z, (h, c))
                if self.arm == 18:
                    gate = torch.sigmoid(self.gate(torch.cat([z, self.state(hh).sigmoid()], 1)))
                    if t:
                        gate = gate * (z != seq[:, t - 1]).any(1, keepdim=True)
                    h, c = h + gate * (hh - h), c + gate * (cc - c)
                else:
                    h, c = hh, cc
        return self.out(torch.cat([self.proj(x), h], 1)).squeeze(-1)


class Geometry(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fn = nn.Sequential(nn.Linear(width, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 4))

    def forward(self, x):
        return self.fn(x)


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


@torch.inference_mode()
def score(folder, features, seq):
    x, seq = (torch.as_tensor(a, dtype=torch.float32) for a in (features, seq))
    if not len(x) or x.shape != (len(x), 24) or seq.shape != (len(x), 8, 9):
        raise ValueError("expected feat (N, 24) and seq (N, 8, 9)")
    if not torch.isfinite(x).all() or not torch.isfinite(seq).all():
        raise ValueError("non-finite inputs")
    scores = {}
    for arm in RANKERS:
        model = Ranker(arm).eval()
        model.load_state_dict(load(folder / f"rank_{arm}.pt"))
        scores[arm] = model(x, seq)
    nets = [Geometry(d).eval() for d in (24, 24, 28)]
    for net, state in zip(nets, load(folder / "geometry.pt"), strict=True):
        net.load_state_dict(state)
    expand = F.softplus(nets[1](x))
    outward = expand * x.new_tensor([-1, -1, 1, 1])
    corrected = outward + 2 * torch.tanh(nets[2](torch.cat([x, expand], 1)))
    return scores, {"direct": nets[0](x), "outward": outward, "corrected": corrected}


@torch.inference_mode()
def read(folder, image):
    model = Reader().eval()
    model.load_state_dict(load(folder / "ctc.pt"))
    crop = torch.from_numpy(crop_tensor(image)).float()[None, None] / 255
    return decode(model(crop))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--crop", type=Path, help="Single line image for the CTC reader")
    parser.add_argument("--candidates", type=Path, help="NPZ for one field from featurize.py")
    args = parser.parse_args()
    torch.set_num_threads(1)
    demo = not (args.crop or args.candidates)
    if demo or args.crop:
        if demo:
            image = Image.new("L", (120, 28), 255)
            ImageDraw.Draw(image).text((4, 4), "Sample 24", fill=0)
        else:
            with Image.open(args.crop) as source:
                image = source.convert("L")
        text, confidence = read(args.weights, image)
        print(json.dumps({"text": text, "mean_symbol_score": confidence}, allow_nan=False))
    if demo or args.candidates:
        if demo:
            x = np.linspace(-1, 1, 72).reshape(3, 24)
            seq = np.linspace(0, 1, 216).reshape(3, 8, 9)
        else:
            with np.load(args.candidates, allow_pickle=False) as data:
                x, seq = data["feat"], data["seq"]
        scores, offsets = score(args.weights, x, seq)
        for arm, logits in scores.items():
            j = int(logits.argmax())
            print(json.dumps({"ranker": arm, "index": j, "score": logits[j].sigmoid().item()},
                             allow_nan=False))
        j = int(scores[10].argmax())
        print(json.dumps({"index": j, "offsets": {k: v[j].tolist() for k, v in offsets.items()}},
                         allow_nan=False))


if __name__ == "__main__":
    main()
