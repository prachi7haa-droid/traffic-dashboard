import cv2
from ultralytics import YOLO
from collections import deque

# Load YOLO model
model = YOLO("yolov8n.pt")

# Vehicle classes to track
VEHICLE_CLASSES = [2, 3, 5, 7]   # car, motorcycle, bus, truck

# Counting memory to avoid double-counting
track_memory = set()

# Congestion buffer for smoothing
congestion_buffer = deque(maxlen=20)

def detect_congestion(vehicle_count):
    if vehicle_count < 5:
        return "LOW", (0, 255, 0)
    elif vehicle_count < 15:
        return "MEDIUM", (0, 255, 255)
    else:
        return "HIGH", (0, 0, 255)

def signal_logic(congestion_level):
    if congestion_level == "HIGH":
        return "GREEN EXTENDED (30 sec)"
    elif congestion_level == "MEDIUM":
        return "NORMAL GREEN (20 sec)"
    else:
        return "SHORT GREEN (10 sec)"

# Input video
cap = cv2.VideoCapture("WhatsApp Video 2025-11-19 at 6.08.59 PM.mp4")
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output_tracking_final.mp4", fourcc, 30, (640, 640))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 640))

    # YOLO inference (tracking mode)
    results = model.track(frame, persist=True)

    vehicle_count = 0

    if results[0].boxes.id is not None:
        ids = results[0].boxes.id.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
        xyxy = results[0].boxes.xyxy.cpu().numpy()

        for box, cls, track_id in zip(xyxy, classes, ids):
            if int(cls) in VEHICLE_CLASSES:
                vehicle_count += 1

                x1, y1, x2, y2 = map(int, box)

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 0), 2)
                cv2.putText(frame, f"ID:{int(track_id)}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 2)

    # Smooth congestion value
    congestion_buffer.append(vehicle_count)
    avg_count = sum(congestion_buffer) / len(congestion_buffer)

    congestion_level, color = detect_congestion(avg_count)
    signal_status = signal_logic(congestion_level)

    # UI Overlays
    cv2.putText(frame, f"Vehicles: {vehicle_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 255, 50), 3)

    cv2.putText(frame, f"Congestion: {congestion_level}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.putText(frame, f"Signal: {signal_status}", (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    out.write(frame)
    cv2.imshow("Tracking Output", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("\n🎉 Processing Complete!")
print("Saved as: output_tracking_final.mp4")
