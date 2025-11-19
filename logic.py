import time
from collections import deque

class TrafficLogic:
    def __init__(self):
        self.count_history = deque(maxlen=30)   # last 30 frames for smoothing
        self.congestion_threshold = 20          # adjust as needed
        self.green_corridor_active = False

    def process_counts(self, class_counts):
        """
        class_counts = {"car": 5, "bus": 2, "motorcycle": 3, ...}
        """
        total_vehicles = (
            class_counts.get("car", 0)
            + class_counts.get("bus", 0)
            + class_counts.get("truck", 0)
            + class_counts.get("motorcycle", 0)
            + class_counts.get("autorickshaw", 0)
        )

        # Save history
        self.count_history.append(total_vehicles)

        # Moving average
        avg_count = sum(self.count_history) / len(self.count_history)

        # Congestion detection
        congestion = avg_count > self.congestion_threshold

        # Green corridor logic
        if congestion and not self.green_corridor_active:
            self.green_corridor_active = True
            signal = "EXTEND GREEN – GREEN CORRIDOR ACTIVATED"

        elif not congestion and self.green_corridor_active:
            self.green_corridor_active = False
            signal = "NORMAL SIGNAL – CORRIDOR OFF"

        else:
            signal = "NORMAL SIGNAL"

        return {
            "total_vehicles": total_vehicles,
            "congestion": congestion,
            "signal_action": signal,
            "green_corridor": self.green_corridor_active,
        }
