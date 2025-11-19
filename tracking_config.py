class TrackingConfig:
    def __init__(self):
        # Input video file
        self.source = "WhatsApp Video 2025-11-19 at 6.08.59 PM.mp4"

        # YOLO model
        self.model_path = "yolov8n.pt"

        # Tracking settings
        self.track_history = True
        self.tracker_type = "bytetrack"  # or "botsort"

        # Vehicle classes
        self.vehicle_classes = [2, 3, 5, 7]  
        # 2 = car, 3 = motorcycle, 5 = bus, 7 = truck

        # Congestion detection threshold
        self.congestion_vehicle_limit = 20

        # Green corridor logic
        self.emergency_vehicle_classes = [5, 7]  # bus/truck as placeholder

        # Output
        self.output_video = "output_tracking.mp4"


