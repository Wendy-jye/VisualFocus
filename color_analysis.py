"""Locate contrast regions without classifying hues."""
import cv2
import numpy as np


def contrast(features, region):
    # Compare mean HSV saturation/value with a band outside the region.
    distance = cv2.distanceTransform(1-region, cv2.DIST_L2, 5)
    band = (distance>0) & (distance<=max(2,round(.06*min(region.shape))))
    delta = features[region>0].mean(axis=0,dtype=np.float64)-features[band].mean(axis=0,dtype=np.float64)
    return float(np.sqrt(np.mean(delta**2))), tuple(delta*100)


def color_map(rgb, masks=None):
    h,w = rgb.shape[:2]
    scale = min(1., 480/max(h,w))
    small = cv2.resize(rgb,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small.astype(np.float32)/255, cv2.COLOR_RGB2HSV)
    v = hsv[:,:,2]
    # Weight saturation by value to suppress colour noise in shadows.
    features = np.stack((hsv[:,:,1]*v,v),axis=2)
    size = min(v.shape)
    local = cv2.GaussianBlur(features,(0,0),max(1.,size*.009))
    context = cv2.blur(local,(2*int(.32*size)+1,)*2)
    background = .55*context + .45*local.mean(axis=(0,1))
    diff = np.maximum(local-background,0)
    score = diff[:,:,0]*.62 + diff[:,:,1]*.38
    mask = (score >= max(.085,.36*float(score.max()))).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*max(1,int(.014*size))+1,)*2)
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    n,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
    regions = []
    for i in range(1,n):
        area = stats[i,-1]/mask.size
        if area < .002 or area > .85:
            continue
        region = np.uint8(labels==i)
        strength, delta = contrast(hsv[:,:,1:], region)
        contours,_ = cv2.findContours(region,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        paths = [np.rint(c/scale).astype(np.int32) for c in contours if cv2.contourArea(c) >= .0005*mask.size]
        if not paths:
            continue
        dist = cv2.distanceTransform(np.pad(region,1),cv2.DIST_L2,5)[1:-1,1:-1]
        y,x = np.unravel_index(dist.argmax(),dist.shape)
        regions.append((strength,area,paths,(int(x/scale),int(y/scale)),delta,i))
    result = rgb.copy()
    radius = max(5,round(.021*max(h,w)))
    rows = []
    for rank,(strength,area,paths,(x,y),delta,label_id) in enumerate(sorted(regions,key=lambda r:-r[0])[:5],1):
        color = (255,201,52) if rank==1 else (85,237,235)
        ink = (10,22,33)
        thick = max(1,radius//8)
        for c,t in [(ink,thick*2+1),(color,thick)]:
            cv2.drawContours(result,paths,-1,c,t,cv2.LINE_AA)
        center = (max(radius,min(w-radius-1,x)),max(radius,min(h-radius-1,y)))
        cv2.circle(result,center,radius+thick,ink,-1,cv2.LINE_AA)
        cv2.circle(result,center,radius,color,-1,cv2.LINE_AA)
        font = radius/24
        (tw,th),_ = cv2.getTextSize(str(rank),0,font,thick)
        cv2.putText(result,str(rank),(center[0]-tw//2,center[1]+th//2),0,font,ink,thick,cv2.LINE_AA)
        if masks is not None:
            masks.append(cv2.resize(np.uint8(labels==label_id),(w,h),interpolation=cv2.INTER_NEAREST)>0)
        rows.append((strength,area,*delta))
    return result,rows
