"""CPU benchmark. Download https://www-sop.inria.fr/members/Neil.Bruce/eyetrackingdata.zip as toronto.zip in VF_DATA."""
from vf_paths import resource_dir
import csv
import io
import time
import zipfile

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from deepgaze_iie import load_iie, predict_iie
from transalnet_static import load_transalnet, predict_transalnet
from unisal_static import load_unisal, predict_unisal


def nss(p, fix):
    assert p.shape == fix.shape and fix.any() and np.isfinite(p).all()
    p = p.astype(float)
    return (p[fix].mean() - p.mean()) / p.std() if p.std() else 0.


def main():
    torch.set_num_threads(4)
    root = resource_dir("VF_DATA", "data")
    folder = "eyetrackingdata/fixdens/"
    with zipfile.ZipFile(root / "toronto.zip") as z:
        data = loadmat(io.BytesIO(z.read(folder+"origfixdata.mat")))["white"]
        images = []
        for i in range(120):
            raw = z.read(folder+f"Original Image Set/{i+1}.jpg")
            rgb = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
            fix = data[0,i] != 0
            assert rgb.shape[:2] == fix.shape
            images.append((rgb,fix))
    y,x = np.indices(images[0][1].shape)
    h,w = y.shape
    center = np.exp(-0.5*(((y-(h-1)/2)/(.25*h))**2+((x-(w-1)/2)/(.25*w))**2))
    scores = {}
    with (root/"toronto_iie_nss.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model","image","unique_fixations","nss","cpu_ms"])
        for name,loader,fn in [("Center",lambda:center,lambda rgb,c:c),
                               ("DeepGazeIIE",load_iie,predict_iie),
                               ("UNISAL",load_unisal,predict_unisal),
                               ("TranSalNet",load_transalnet,predict_transalnet)]:
            model = loader()
            fn(images[0][0],model)
            values, times = [], []
            for i,(rgb,fix) in enumerate(images,1):
                start = time.perf_counter()
                p = fn(rgb,model)
                ms = 1000*(time.perf_counter()-start)
                values.append(nss(p,fix))
                times.append(ms)
                writer.writerow([name,i,fix.sum(),values[-1],ms])
            f.flush()
            scores[name] = np.array(values)
            print(name, np.mean(values), np.median(times),flush=True)
            del model
    delta = scores["TranSalNet"]-scores["UNISAL"]
    boot = np.random.default_rng(42).choice(delta,(10000,len(delta))).mean(axis=1)
    print("TranSalNet minus UNISAL",delta.mean(),np.percentile(boot,[2.5,97.5]),(delta>0).sum())


if __name__ == "__main__":
    main()
