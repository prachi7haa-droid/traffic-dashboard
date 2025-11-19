CONFIG = {
    "vehicle_classes": ["car", "motorcycle", "bus", "truck"],
    "person_class": "person",

    # Counting line (horizontal)
    "count_line": {
        "start": (50, 350),
        "end": (600, 350)
    },

    # Congestion detection
    "congestion": {
        "frame_window": 30,
        "threshold": 20
    },

    # Signal timing
    "traffic_signal": {
        "base_green": 20,
        "max_green": 40,
        "queue_factor": 1.2
    },

    # Green corridor
    "green_corridor": {
        "enable": True,
        "ambulance_class": "ambulance",
        "extend_green_time": 25
    },

    # 360-degree camera settings
    "camera": {
        "fisheye_mode": True,
        "stitching": False
    }
}
