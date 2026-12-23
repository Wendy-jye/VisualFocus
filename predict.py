"""Shared image loading and visualization. CLI uses DeepGaze IIE."""
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

def read(file):
    with Image.open(file) as img:
        if img.format not in ("JPEG", "PNG", "WEBP"):
            raise ValueError(f"实际格式为 {img.format}，请导出为 JPG、PNG 或 WebP 后重试。")
        if img.width * img.height > 64_000_000:
            raise ValueError(f"图片为 {img.width} × {img.height}，超过 6400 万像素。请缩小尺寸后重试。")
        # Decode JPEG at reduced resolution and shrink before making color copies.
        img.draft("RGB", (1600, 1600))
        img.thumbnail((1600, 1600))
        small = ImageOps.exif_transpose(img).convert("RGBA")
        base = Image.new("RGB", small.size, "white")
        base.paste(small, mask=small.getchannel("A"))
        return np.array(base)

def render(rgb,p, masks=None):
    h,w = p.shape
    heat = cv2.applyColorMap(np.uint8(255*p/p.max()),cv2.COLORMAP_TURBO)[:,:,::-1]
    overlay = cv2.addWeighted(rgb,.58,heat,.42,0)
    marked = rgb.copy()
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed
    # Split connected ridges at saddles, then retain compact peak cores.
    scale = min(1, 480/max(h,w))
    grid = cv2.resize(p/p.max(), (max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    valid = (grid >= .15) & (grid * p.max()*p.size > 2.5)
    seeds = h_maxima(grid,.055).astype(bool) & valid
    _, markers = cv2.connectedComponents(seeds.astype('uint8'))
    zones = watershed(-grid, markers, mask=valid)
    full = cv2.resize(zones.astype('float32'),(w,h),interpolation=cv2.INTER_NEAREST)
    boxes = []
    radius = max(6,round(max(w,h)*.018))
    for i in sorted(range(1,int(markers.max())+1),key=lambda j: -grid[markers==j].max())[:5]:
        zone = full==i
        if not zone.any():
            continue
        top = p[zone].max()
        core = zone & (p >= .60*top) & (p*p.size>2.5)
        if core.sum() < .0005*p.size:
            continue
        if masks is not None:
            masks.append(core)
        contours,_ = cv2.findContours(core.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        boxes.append((float(top/p.max()),float(p[core].sum()),contours))
    boxes.sort(key=lambda b:-b[0])
    for rank,(_,_,contours) in enumerate(boxes,1):
        color = (255,197,56) if rank==1 else (88,235,232)
        for c,t in [((14,30,42),max(3,radius//4)),(color,max(1,radius//7))]:
            cv2.drawContours(marked,contours,-1,c,t,cv2.LINE_AA)
        left,up,_,_ = cv2.boundingRect(max(contours,key=cv2.contourArea))
        center = (max(radius,left-radius),max(radius,up-radius))
        cv2.circle(marked,center,radius,color,-1,cv2.LINE_AA)
        size = radius/24
        thick = max(1,radius//9)
        (tw,th),_ = cv2.getTextSize(str(rank),0,size,thick)
        cv2.putText(marked,str(rank),(center[0]-tw//2,center[1]+th//2),0,size,(10,20,34),thick,cv2.LINE_AA)
    y,x = np.unravel_index(p.argmax(),p.shape)
    for color,r in [((0,0,0),9),((255,255,255),7)]:
        cv2.circle(overlay,(x,y),r,color,2,cv2.LINE_AA)
    return marked, heat, overlay, [(strength,mass) for strength,mass,_ in boxes],(int(x),int(y))

if __name__ == "__main__":
    import sys
    from deepgaze_iie import load_iie, predict_iie
    model = load_iie()
    for file in sys.argv[1:]:
        rgb = read(file)
        start = time.perf_counter()
        p = predict_iie(rgb,model)
        elapsed = time.perf_counter()-start
        assert np.isfinite(p).all() and np.isclose(p.sum(),1)
        marked,heat,overlay,boxes,peak = render(rgb,p)
        out = Path("outputs")/"DeepGazeIIE"/Path(file).stem
        out.mkdir(parents=True,exist_ok=True)
        for name,img in zip(["marked","heat","overlay"],[marked,heat,overlay]):
            Image.fromarray(img).save(out/(name+".png"))
        print(file,p.shape,elapsed,boxes,peak)
