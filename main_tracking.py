from ultralytics import YOLO
import cv2
from tracking_config import TrackingConfig

cfg = TrackingConfig()
model = YOLO(cfg.model_path)

# Counters
vehicle_count = 0
frame_vehicle_count = 0
congestion_frames = 0

# Open video
cap = cv2.VideoCapture(cfg.source)

output_writer = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run tracking
    results = model.track(frame, persist=True)

    frame_vehicle_count = 0

    # Process detections
    if results[0].boxes is not None:
        for box in results[0].boxes:
            cls = int(box.cls[0])

            if cls in cfg.vehicle_classes:
                frame_vehicle_count += 1
                vehicle_count += 1

    # Congestion logic
    if frame_vehicle_count > cfg.congestion_vehicle_limit:
        congestion_frames += 1
        status_text = "CONGESTION: HIGH"
        color = (0, 0, 255)
    else:
        status_text = "Traffic Normal"
        color = (0, 255, 0)

    # Write info on frame
    cv2.putText(frame, f"Frame Count: {frame_vehicle_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.putText(frame, f"Total Vehicles: {vehicle_count}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.putText(frame, f"{status_text}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    # Save output video
    if output_writer is None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        output_writer = cv2.VideoWriter(cfg.output_video, fourcc, 20,
                                        (frame.shape[1], frame.shape[0]))

    output_writer.write(frame)

cap.release()
output_writer.release()
print("Processing Complete. Saved as:", cfg.output_video)

