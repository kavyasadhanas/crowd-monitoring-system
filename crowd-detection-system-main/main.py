import cv2
import torch
import pandas as pd
from ultralytics import YOLO
from datetime import datetime
import time
import os
from config import *

from analytics.density_analyzer import analyze_density
from analytics.behavior_analyzer import analyze_behavior
from analytics.predictor import predict_crowd


# ---------- SMART ALERT ----------
def smart_alert(risk_level, prediction, density_level):

    if (
        risk_level == "DANGER"
        and prediction in ["Increasing","Rapid Increase"]
        and density_level == "HIGH"
    ):
        return True

    return False


# ---------- DASHBOARD PANEL ----------
def draw_dashboard(frame, data):

    h, w, _ = frame.shape

    panel_width = 260
    overlay = frame.copy()

    cv2.rectangle(overlay, (w-panel_width,0), (w,h), (0,0,0), -1)
    frame = cv2.addWeighted(overlay,0.6,frame,0.4,0)

    x = w-panel_width+20
    y = 40
    gap = 40

    cv2.putText(frame,"SYSTEM PANEL",(x,y),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
    y+=gap

    for label,value in data.items():

        cv2.putText(frame,f"{label}: {value}",
                    (x,y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,(255,255,255),2)
        y+=gap

    return frame


# ---------- SYSTEM SETUP ----------
torch.set_num_threads(4)
os.makedirs("logs", exist_ok=True)

model = YOLO(MODEL_NAME)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)


# ---------- CAMERA AUTO DETECT ----------
cap = None
for i in range(3):
    temp = cv2.VideoCapture(i)
    if temp.isOpened():
        cap = temp
        print(f"Camera detected at index {i}")
        break

if cap is None:
    print("No camera detected")
    exit()

print("System Running... Press Q to quit.")

prev_time = 0
unique_ids = set()

# ---------- BLINK CONTROL ----------
blink_state = False
last_blink = time.time()


# ---------- MAIN LOOP ----------
while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

    # ---------- DETECTION ----------
    results = model.track(
        frame,
        persist=True,
        conf=CONF_THRESHOLD,
        verbose=False
    )

    current_ids = set()
    tracks = []

    for r in results:
        boxes = r.boxes

        if boxes.id is not None:
            for box, track_id, cls in zip(boxes.xyxy, boxes.id, boxes.cls):

                if int(cls) == 0:
                    track_id = int(track_id)
                    current_ids.add(track_id)
                    unique_ids.add(track_id)

                    x1, y1, x2, y2 = map(int, box)

                    tracks.append({"id": track_id, "bbox":[x1,y1,x2,y2]})

                    cv2.rectangle(frame, (x1, y1), (x2, y2),
                                  (0,255,0), 2)

                    cv2.putText(frame, f"ID {track_id}",
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (255,0,0), 2)

    current_count = len(current_ids)

    # ---------- MEMBER 2 ----------
    density_level, heatmap, json_data = analyze_density(frame, tracks)

    # ---------- MEMBER 3 ----------
    avg_speed, direction, abnormal, risk, risk_level = analyze_behavior(tracks)

    # ---------- PREDICTION ----------
    prediction = predict_crowd(current_count)

    # ---------- SMART ALERT ----------
    alert = smart_alert(risk_level, prediction, density_level)

    # ---------- FPS ----------
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time

    # ---------- DASHBOARD ----------
    dashboard_data = {
        "Count": current_count,
        "Density": density_level,
        "Speed": int(avg_speed),
        "Direction": direction,
        "Risk": risk_level,
        "Trend": prediction
    }

    frame = draw_dashboard(frame, dashboard_data)

    # ---------- BLINK LOGIC ----------
    if time.time() - last_blink > 0.5:
        blink_state = not blink_state
        last_blink = time.time()

    # ---------- ALERT ANIMATION ----------
    if alert and blink_state:

        overlay = frame.copy()
        cv2.rectangle(overlay,(0,0),(frame.shape[1],80),(0,0,255),-1)
        frame = cv2.addWeighted(overlay,0.4,frame,0.6,0)

        cv2.putText(frame,"!!! DANGER ALERT !!!",
                    (220,55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,(255,255,255),4)

    # ---------- LOG ----------
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pd.DataFrame([[timestamp, current_count]],
        columns=["Timestamp","Count"])\
        .to_csv(LOG_FILE, mode='a', header=False, index=False)

    # ---------- HEATMAP ----------
    frame = cv2.addWeighted(frame, 0.75, heatmap, 0.25, 0)

    # ---------- SHOW ----------
    cv2.imshow("Crowd Monitoring System", frame)

    print(json_data)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
