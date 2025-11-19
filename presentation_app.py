# presentation_app.py
# Streamlit presentation app: upload -> process (YOLO) -> dashboard + download + conversion hint

import streamlit as st
import tempfile
import os
import time
from pathlib import Path
import subprocess

# Try imports that can fail in some environments — we'll show helpful messages
try:
    import cv2
except Exception as e:
    st.stop()

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

import numpy as np

# -- UI layout
st.set_page_config(page_title="AI Traffic Showcase", layout="wide")
st.title("🚦 AI Traffic Showcase — Upload → YOLO+Tracking → Dashboard")

st.sidebar.header("Configuration")
model_path = st.sidebar.text_input("YOLO model path", value="yolov8n.pt")
ffmpeg_path = st.sidebar.text_input("FFmpeg executable (leave blank if ffmpeg is in PATH)", value="ffmpeg")
run_button = st.sidebar.button("Run demo (start processing)")

uploaded = st.file_uploader("Upload a traffic video (mp4 / mov / avi)", type=["mp4", "mov", "avi"])

# Simple vehicle class set (COCO ids)
VEHICLE_CLASS_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

def is_vehicle(cls_id):
    return cls_id in VEHICLE_CLASS_IDS

def traffic_light(count):
    # You said: heavy -> green, less -> red
    if count > 12:
        return "GREEN", "Heavy traffic — give green priority"
    elif count > 5:
        return "YELLOW", "Moderate traffic"
    else:
        return "RED", "Low traffic"

def annotate_frame(frame, results, vehicle_count, light):
    out = frame.copy()
    # basic drawing of boxes from ultralytics Results (safe parsing)
    try:
        boxes = results[0].boxes
        for box in boxes:
            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = map(int, xyxy)
            cls = int(box.cls[0].item()) if hasattr(box.cls, 'item') else int(box.cls[0])
            conf = float(box.conf[0]) if hasattr(box.conf, 'item') else float(box.conf[0])
            label = VEHICLE_CLASS_IDS.get(cls, str(cls))
            color = (0,255,0) if is_vehicle(cls) else (255,0,0)
            cv2.rectangle(out, (x1,y1), (x2,y2), color, 2)
            cv2.putText(out, f"{label} {conf:.2f}", (x1, max(0,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
    except Exception:
        pass

    # Overlay vehicle count & traffic light box
    cv2.rectangle(out, (10,10), (360,90), (0,0,0), -1)
    cv2.putText(out, f"Vehicles (frame): {vehicle_count}", (20,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    # traffic light
    color = (0,0,255)
    if light == "GREEN":
        color = (0,200,0)
    elif light == "YELLOW":
        color = (0,200,200)
    cv2.circle(out, (300, 45), 16, color, -1)
    cv2.putText(out, light, (330,50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    return out

def process_and_annotate(input_path, output_path, model_path='yolov8n.pt', show_progress=False):
    if YOLO is None:
        raise RuntimeError("Ultralytics YOLO not available. Install with: pip install ultralytics")

    model = YOLO(model_path)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (w,h))

    frame_idx = 0
    total_vehicles = 0
    max_frame_veh = 0
    per_frame_counts = []

    start = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        # detect
        results = model(frame)  # results[0] is the Results object
        # count vehicles
        count = 0
        try:
            for box in results[0].boxes:
                cls = int(box.cls[0].item()) if hasattr(box.cls, 'item') else int(box.cls[0])
                if is_vehicle(cls):
                    count += 1
        except Exception:
            pass

        per_frame_counts.append(count)
        total_vehicles += count
        max_frame_veh = max(max_frame_veh, count)
        light, _ = traffic_light(count)
        annotated = annotate_frame(frame, results, count, light)
        out.write(annotated)

        if show_progress and (frame_idx % 50 == 0):
            elapsed = time.time() - start
            st.write(f"Processed {frame_idx} frames — last frame vehicles: {count} — elapsed {elapsed:.1f}s")

    cap.release()
    out.release()
    elapsed = time.time() - start
    stats = {
        "frames_processed": frame_idx,
        "total_vehicles": total_vehicles,
        "avg_vehicles_per_frame": (sum(per_frame_counts)/len(per_frame_counts)) if per_frame_counts else 0,
        "time_seconds": elapsed,
        "output_file": str(output_path),
    }
    return stats, per_frame_counts

# -- Main flow
if uploaded is None:
    st.info("Upload a normal traffic video on the left. When ready, press the 'Run demo' button in the sidebar.")
    st.stop()

# Save uploaded to a temp file
temp_dir = Path.cwd() / "presentation_temp"
temp_dir.mkdir(exist_ok=True)
input_file = temp_dir / ("uploaded_input" + Path(uploaded.name).suffix)
with open(input_file, "wb") as f:
    f.write(uploaded.read())

st.success(f"Saved uploaded video to: {input_file}")
st.video(str(input_file))  # initial raw video preview

if not run_button:
    st.warning("Press 'Run demo' in the sidebar to start processing (this will run YOLO and create an annotated output).")
    st.stop()

# Processing
out_file = temp_dir / "output_annotated.mp4"
st.info("Processing started — this may take time depending on CPU/GPU and video length. Progress messages appear below.")

try:
    stats, per_counts = process_and_annotate(input_file, out_file, model_path=model_path, show_progress=True)
except Exception as e:
    st.error(f"Processing failed: {e}")
    st.stop()

st.success("Processing finished.")
st.write("### Stats")
st.json(stats)

# Show annotated video
st.write("### Annotated output (presentation)")
st.video(str(out_file))

# Traffic summary widgets
col1, col2, col3 = st.columns(3)
col1.metric("Frames processed", stats["frames_processed"])
col2.metric("Total vehicles (sum of frames)", stats["total_vehicles"])
col3.metric("Avg vehicles per frame", f"{stats['avg_vehicles_per_frame']:.2f}")

# Congestion level overall (simple heuristic using average vehicles)
avg = stats["avg_vehicles_per_frame"]
overall_light, overall_msg = traffic_light(avg)
st.markdown(f"## Overall traffic light: **{overall_light}** — {overall_msg}")

# Download button
with open(out_file, "rb") as f:
    st.download_button("Download annotated video", data=f, file_name=out_file.name, mime="video/mp4")

# Provide FFmpeg command to convert to phone-friendly MP4 (if phone can't play)
st.markdown("### Convert for phone (WhatsApp-friendly) — FFmpeg")
st.code(f'{ffmpeg_path} -i "{out_file}" -c:v libx264 -preset fast -crf 23 -c:a aac -b:a 128k output_phone_compatible.mp4')

st.info("To convert: run the command above in your terminal (you need FFmpeg installed). The new file `output_phone_compatible.mp4` should be playable on phones and smaller in size.")

# Provide file explorer open command (Win+R)
explorer_cmd = f'explorer.exe /select,\"{out_file.resolve()}\"'
st.markdown("### Open output in File Explorer (Win+R)")
st.code(explorer_cmd)
st.markdown("Press `Win+R`, paste the command above and press Enter — Explorer will open and select the annotated file.")

st.write("### Per-frame vehicle counts (first 200 frames preview)")
st.write(per_counts[:200])
