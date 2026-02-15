import numpy as np
import cv2
import json
import time

history = []

def analyze_density(frame, tracks):

    global history

    h, w, _ = frame.shape
    count = len(tracks)

    # ---------- Smooth Count ----------
    history.append(count)
    if len(history) > 10:
        history.pop(0)

    smooth_count = sum(history)/len(history)

    # ---------- Density Value ----------
    density_value = smooth_count/(h*w)

    # ---------- Density Level ----------
    if smooth_count < 5:
        level = "LOW"
    elif smooth_count < 15:
        level = "MEDIUM"
    else:
        level = "HIGH"

    # ---------- Heatmap ----------
    heatmap = np.zeros((h,w), dtype=np.float32)

    for t in tracks:
        x1,y1,x2,y2 = t["bbox"]
        cx = int((x1+x2)/2)
        cy = int((y1+y2)/2)
        heatmap[cy,cx]+=1

    heatmap = cv2.GaussianBlur(heatmap,(31,31),0)
    heatmap = cv2.normalize(heatmap,None,0,255,cv2.NORM_MINMAX)
    heatmap = heatmap.astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap,cv2.COLORMAP_JET)

    # ---------- Zone Analysis ----------
    rows, cols = 3,3
    zones = [0]*9

    for t in tracks:
        x1,y1,x2,y2 = t["bbox"]
        cx = (x1+x2)//2
        cy = (y1+y2)//2

        col = min(int(cx/(w/cols)), cols-1)
        row = min(int(cy/(h/rows)), rows-1)

        zone_index = row*cols + col
        zones[zone_index]+=1

    max_zone = zones.index(max(zones)) if zones else 0

    # ---------- JSON ----------
    data = {
        "timestamp": time.strftime("%H:%M:%S"),
        "count": count,
        "smoothed_count": round(smooth_count,2),
        "density": level,
        "density_value": round(density_value,6),
        "zones": zones,
        "max_zone": max_zone
    }

    json_output = json.dumps(data, indent=4)

    return level, heatmap, json_output
