"""Cross-score exactly the same mask and neighbourhood for both channels."""
import cv2
import numpy as np

PALETTE = {"AI":(255,194,54),"色彩":(74,229,243),"共同":(222,155,255)}


def combine(ai, color):
    # Match strongest pairs first, including a small region inside a larger one.
    pairs = []
    for i,m in enumerate(ai):
        for j,c in enumerate(color):
            overlap = np.count_nonzero(m & c)/max(1,min(m.sum(),c.sum()))
            if overlap >= .45:
                pairs.append((overlap,i,j))
    used_ai, used_color = set(), set()
    groups = []
    for _,i,j in sorted(pairs,reverse=True):
        if i in used_ai or j in used_color:
            continue
        used_ai.add(i)
        used_color.add(j)
        groups.append((ai[i] | color[j],"共同",(ai[i],color[j])))
    groups.extend((m,"AI",()) for i,m in enumerate(ai) if i not in used_ai)
    groups.extend((m,"色彩",()) for j,m in enumerate(color) if j not in used_color)
    return groups


def measure(p, sv, mask, details=False):
    dist = cv2.distanceTransform(np.uint8(~mask),cv2.DIST_L2,5)
    ring = (dist>0) & (dist<=max(2,round(.06*min(p.shape))))
    inside = p[mask]
    a,b = inside.mean(dtype=float),p[ring].mean(dtype=float)
    attention = max(0.,(a-b)/max(a+b,1e-30))
    if sv is None:
        return attention,None,float(inside.sum(dtype=float))
    delta = sv[mask].mean(axis=0,dtype=float)-sv[ring].mean(axis=0,dtype=float)
    color = float(np.sqrt(np.mean(delta**2)))
    if details:
        return color,float(mask.mean()),*(delta*100)
    return attention,color,float(inside.sum(dtype=float))


def summarize(rgb,p,ai,colors):
    sv = cv2.cvtColor(rgb.astype(np.float32)/255,cv2.COLOR_RGB2HSV)[:,:,1:] if colors is not None else None
    summaries = []
    sets = [[(m,"AI",()) for m in ai]]
    if colors is not None:
        # Establish the same order for contours, badges, exports and table rows.
        joint = combine(ai,colors)
        joint.sort(key=lambda item: p[item[0]].sum(dtype=float), reverse=True)
        sets.append(joint[:4])
    for groups in sets:
        out = rgb.copy()
        rows = []
        r = max(6,round(.021*max(p.shape)))
        ink = (15,24,36)
        line = max(1,r//8)
        used = []
        for i,(mask,source,parts) in enumerate(groups,1):
            if parts:
                scores = [measure(p,sv,m)[:2] for m in parts]
                att,col = np.mean(scores,axis=0)
                rows.append((source,att,col,float(p[mask].sum(dtype=float))))
            else:
                rows.append((source,*measure(p,sv,mask)))
            color = PALETTE[source]
            paths,_ = cv2.findContours(np.uint8(mask),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            for c,width in [(ink,2*line+1),(color,line)]:
                cv2.drawContours(out,paths,-1,c,width,cv2.LINE_AA)
            d = cv2.distanceTransform(np.pad(np.uint8(mask),1),cv2.DIST_L2,5)[1:-1,1:-1]
            for xy in used:
                cv2.circle(d,xy,3*r,0,-1)
            if not d.any():
                d = mask.astype(np.float32)
            y,x = np.unravel_index(d.argmax(),d.shape)
            used.append((int(x),int(y)))
        for i,((source,*_),xy) in enumerate(zip(rows,used),1):
            cv2.circle(out,xy,r+line,ink,-1,cv2.LINE_AA)
            cv2.circle(out,xy,r,PALETTE[source],-1,cv2.LINE_AA)
            font = r/(24 if i<10 else 32)
            (w,h),_ = cv2.getTextSize(str(i),0,font,line)
            cv2.putText(out,str(i),(xy[0]-w//2,xy[1]+h//2),0,font,ink,line,cv2.LINE_AA)
        summaries.append((out,rows))
    if colors is None:
        summaries.append((None, []))
    summaries.append([measure(p,sv,m,details=True) for m in (colors or [])])
    return summaries
