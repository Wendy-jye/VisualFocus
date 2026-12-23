"""Static inference for LJOVO/TranSalNet, ResNet-50 variant."""
from vf_paths import resource_dir
import sys
import types
import cv2
import numpy as np
import torch

REV = "a2aba83e3b8f54c47b712511bf4f515f236326ed"


def load_transalnet():
    root = resource_dir("VF_TRANSALNET", "models/transalnet")
    package = types.ModuleType("_vf_transalnet")
    package.__path__ = [str(root / ("TranSalNet-"+REV))]
    sys.modules[package.__name__] = package
    from _vf_transalnet.static_res import TranSalNet
    state = torch.load(root/"res.pth",map_location="cpu",weights_only=True)
    model = TranSalNet()
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def predict_transalnet(rgb, model):
    h,w = rgb.shape[:2]
    H,W = max(1,min(288,h*384//w)),max(1,min(384,w*288//h))
    y,x = (288-H)//2,(384-W)//2
    # Match the upstream OpenCV BGR sample, keeping floating point output.
    canvas = np.ones((288,384,3),np.uint8)
    canvas[y:y+H,x:x+W] = cv2.resize(rgb[:,:,::-1],(W,H))
    tensor = torch.from_numpy(canvas).permute(2,0,1)[None].float()/255
    scores = model(tensor)[0,0].cpu().numpy()
    scores = cv2.resize(scores[y:y+H,x:x+W],(w,h))
    if not np.isfinite(scores).all() or scores.min()<0 or scores.sum()<=0:
        raise ValueError("Invalid TranSalNet saliency map")
    return scores/scores.sum(dtype=np.float64).item()
