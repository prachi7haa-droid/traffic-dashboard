import time

class TrafficLogic:
    def __init__(self):
        self.vehicle_count = 0
        self.congestion_level = "LOW"
        self.green_time = 20   # default seconds
        self.red_time = 30     # default seconds

    def update_counts(self, count):
        self.vehicle_count = count

        # CONGESTION LOGIC
        if count < 20:
            self.congestion_level = "LOW"
            self.green_time = 20
        elif 20 <= count < 40:
            self.congestion_level = "MEDIUM"
            self.green_time = 30
        else:
            self.congestion_level = "HIGH"
            self.green_time = 45  # extend green for heavy traffic

        return {
            "vehicle_count": self.vehicle_count,
            "congestion": self.congestion_level,
            "green_time": self.green_time
        }

    def green_corridor(self, ambulance_detected):
        if ambulance_detected:
            return "GREEN CORRIDOR ACTIVATED — All signals set to GREEN"
        else:
            return "No emergency vehicle"

