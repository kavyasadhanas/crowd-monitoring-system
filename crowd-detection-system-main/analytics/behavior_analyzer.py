import math
import time
from collections import defaultdict

previous_positions = {}
previous_time = time.time()

speed_history = defaultdict(list)

def analyze_behavior(tracks):

    global previous_positions, previous_time

    current_time = time.time()
    dt = current_time - previous_time
    previous_time = current_time

    speeds = []
    directions = []
    abnormal_ids = []

    for person in tracks:

        pid = person["id"]
        x1,y1,x2,y2 = person["bbox"]

        cx = (x1+x2)//2
        cy = (y1+y2)//2

        if pid in previous_positions:

            px, py = previous_positions[pid]

            dx = cx - px
            dy = cy - py

            distance = math.sqrt(dx*dx + dy*dy)
            speed = distance/dt if dt>0 else 0

            speeds.append(speed)
            speed_history[pid].append(speed)

            # abnormal speed detection
            if speed > 80:
                abnormal_ids.append(pid)

            # direction
            if abs(dx) > abs(dy):
                directions.append("Right" if dx>0 else "Left")
            else:
                directions.append("Down" if dy>0 else "Up")

        previous_positions[pid] = (cx,cy)

    avg_speed = sum(speeds)/len(speeds) if speeds else 0

    # dominant direction
    dominant_dir = max(set(directions), key=directions.count) if directions else "None"

    # ---------- Risk Score ----------
    risk = 0

    if avg_speed > 20:
        risk += 30

    if len(abnormal_ids) > 0:
        risk += 40

    if len(tracks) > 10:
        risk += 30

    risk = min(risk,100)

    # ---------- Risk Level ----------
    if risk < 30:
        level = "SAFE"
    elif risk < 70:
        level = "WARNING"
    else:
        level = "DANGER"

    return avg_speed, dominant_dir, abnormal_ids, risk, level
