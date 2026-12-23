"""UNISAL static SALICON inference. See UNISAL.md for upstream details."""
import json
from vf_paths import resource_dir
import sys
import types

import torch
from PIL import Image
import numpy as np

REV = "7f8ca1a7ecb3dbc1bf7fca837cb6186a85ac27d9"


def load_unisal():
    root = resource_dir("VF_UNISAL", "models/unisal/unisal-" + REV)
    # Import only the inference modules, skipping upstream training imports.
    pkg = types.ModuleType("_vf_unisal")
    pkg.__path__ = [str(root / "unisal")]
    sys.modules[pkg.__name__] = pkg
    from _vf_unisal.model import UNISAL
    run = root / "training_runs/pretrained_unisal"
    cfg = json.loads((run / "UNISAL.json").read_text())
    cfg["cnn_cfg"]["pretrained"] = False
    cfg["verbose"] = 0
    model = UNISAL(**cfg)
    model.load_state_dict(torch.load(run / "weights_best.pth",map_location="cpu",weights_only=True))
    return model.eval()


@torch.inference_mode()
def predict_unisal(rgb, model):
    h,w = rgb.shape[:2]
    sizes = [(a*32,b*32) for a in range(7,14) for b in range(7,14) if 100<=a*b<=120]
    H,W = min(sizes,key=lambda ab:abs(np.log(ab[0]*w/(ab[1]*h))))
    img = Image.fromarray(rgb).resize((W,H), Image.Resampling.LANCZOS)
    x = torch.from_numpy(np.array(img)).float()/255
    x = (x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
    out = model(x.permute(2,0,1)[None,None],source="SALICON",static=True,target_size=(h,w))
    p = out.reshape(h,w).exp().numpy()
    if not np.isfinite(p).all() or not p.sum()>0:
        raise ValueError("Invalid UNISAL output")
    return p/p.sum()
