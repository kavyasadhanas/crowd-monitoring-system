import cv2
import numpy as np

def analyze_crowd(frame, tracks):

    h, w, _ = frame.shape
    count = len(tracks)

    density = count / (h*w)

    if count < 10:
        level = "LOW"
    elif count < 25:
        level = "MEDIUM"
    else:
        level = "HIGH"

    heatmap = np.zeros((h,w), dtype=np.float32)

    for t in tracks:
        x1,y1,x2,y2 = t["bbox"]
        cx = int((x1+x2)/2)
        cy = int((y1+y2)/2)
        heatmap[cy,cx]+=1

    heatmap = cv2.GaussianBlur(heatmap,(51,51),0)
    heatmap = cv2.normalize(heatmap,None,0,255,cv2.NORM_MINMAX)
    heatmap = heatmap.astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap,cv2.COLORMAP_JET)

    return count, density, level, heatmap
