import cv2
import time
from ultralytics import YOLO
from tracking_config import TRACKING_CONFIG

# Load YOLO model
model = YOLO("yolov8n.pt")

# Tracking variables
vehicle_count = 0
active_ids = set()

def is_vehicle(cls):
    return cls in ["car", "motorcycle", "truck", "bus"]

def process_video(input_video):
    cap = cv2.VideoCapture(input_video)

    congestion_frames = 0
    total_frames = 0

    green_corridor_active = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1

        results = model.track(frame, persist=True, imgsz=640)

        boxes = results[0].boxes
        current_vehicles = 0

        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                track_id = int(box.id[0]) if box.id is not None else None

                if is_vehicle(cls_name):
                    current_vehicles += 1

                    if track_id is not None and track_id not in active_ids:
                        active_ids.add(track_id)

        # Step 1: Vehicle Count
        vehicle_count = len(active_ids)

        # Step 2: Congestion Detection
        if current_vehicles >= TRACKING_CONFIG["CONGESTION_THRESHOLD"]:
            congestion_frames += 1

        congestion_ratio = congestion_frames / total_frames
        congestion = congestion_ratio >= TRACKING_CONFIG["CONGESTION_DURATION"]

        # Step 3: Green Corridor Logic
        if congestion:
            green_corridor_active = True
        else:
            green_corridor_active = False

        # Display on screen
        cv2.putText(frame, f"Vehicles: {vehicle_count}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(frame, f"Congestion: {congestion}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        if green_corridor_active:
            cv2.putText(frame, "GREEN CORRIDOR ACTIVE", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)

        cv2.imshow("Traffic Analysis", frame)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\n==== FINAL REP
