"""Offline DeepGaze IIE evaluation with the official MIT1003 center prior."""
from vf_paths import resource_dir
import sys
from collections import OrderedDict

import numpy as np
import torch
from scipy.ndimage import zoom
from scipy.special import logsumexp


def load_iie():
    root = resource_dir("VF_IIE", "models/deepgaze_iie")
    sys.path.insert(0, str(root / "iie"))
    from deepgaze_pytorch import deepgaze2e as dg
    from deepgaze_pytorch.resnet import resnet50, resnext50_32x4d
    from deepgaze_pytorch.densenet import densenet201
    from deepgaze_pytorch.features.efficientnet_pytorch import EfficientNet
    from deepgaze_pytorch.features.normalizer import Normalizer

    # The full checkpoint includes all backbone weights. Skip separate downloads.
    constructors = {
        "RGBShapeNetC": lambda: torch.nn.Sequential(OrderedDict(module=resnet50())),
        "RGBEfficientNetB5": lambda: EfficientNet.from_name("efficientnet-b5"),
        "RGBDenseNet201": densenet201,
        "RGBResNext50": resnext50_32x4d,
    }
    def factory(path):
        build = constructors[path.split(".")[-1]]
        return lambda: torch.nn.Sequential(Normalizer(), build())

    from unittest.mock import patch
    with patch.object(dg, "import_class", factory):
        model = dg.DeepGazeIIE(pretrained=False)
    state = torch.load(root/"deepgaze2e.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval(), np.load(root/"centerbias_mit1003.npy", allow_pickle=False)


@torch.inference_mode()
def predict_iie(rgb, bundle):
    model, prior = bundle
    h,w = rgb.shape[:2]
    bias = zoom(prior, (h/prior.shape[0], w/prior.shape[1]), order=0, mode="nearest")
    bias -= logsumexp(bias)
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1)[None].float()
    logits = model(x, torch.from_numpy(bias)[None].float())
    p = logits.exp().numpy().reshape(h,w)
    if not np.isfinite(p).all() or not p.sum()>0:
        raise ValueError("Invalid DeepGaze IIE prediction")
    return p/p.sum(dtype=float).item()
