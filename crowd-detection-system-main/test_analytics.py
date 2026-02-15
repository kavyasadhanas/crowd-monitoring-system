import numpy as np
from analytics.crowd_analytics import analyze_crowd

frame = np.zeros((720,1280,3), dtype=np.uint8)

tracks = [
    {"id":1,"bbox":[100,200,150,300]},
    {"id":2,"bbox":[400,100,450,250]},
    {"id":3,"bbox":[700,300,760,420]}
]

print(analyze_crowd(frame,tracks))
