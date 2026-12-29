
import math


class VehicleTracker:

    def __init__(self, max_disappeared=15, max_distance=100):
        self.next_id = 1
        self.vehicles = {}
        self.disappeared = {}

        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def get_centroid(self, box):
        x1, y1, x2, y2 = box

        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        return (center_x, center_y)

    def update(self, detections):

        if not detections:
            for vehicle_id in list(self.disappeared):
                self.disappeared[vehicle_id] += 1

                if self.disappeared[vehicle_id] > self.max_disappeared:
                    del self.vehicles[vehicle_id]
                    del self.disappeared[vehicle_id]

            return []

        current_centroids = [
            self.get_centroid(item["box"])
            for item in detections
        ]

        # Register all detections when no vehicles are being tracked
        if not self.vehicles:
            for detection, centroid in zip(detections, current_centroids):
                self.register(detection, centroid)

            return self.get_results()

        vehicle_ids = list(self.vehicles.keys())
        previous_centroids = [
            self.vehicles[vehicle_id]["centroid"]
            for vehicle_id in vehicle_ids
        ]

        distances = []

        for old_centroid in previous_centroids:
            row = []

            for new_centroid in current_centroids:
                distance = math.dist(old_centroid, new_centroid)
                row.append(distance)

            distances.append(row)

        matched_vehicles = set()
        matched_detections = set()

        # Greedy nearest-distance matching
        candidates = []

        for old_index, row in enumerate(distances):
            for new_index, distance in enumerate(row):
                if distance <= self.max_distance:
                    candidates.append(
                        (distance, old_index, new_index)
                    )

        candidates.sort()

        for distance, old_index, new_index in candidates:

            if old_index in matched_vehicles:
                continue

            if new_index in matched_detections:
                continue

            vehicle_id = vehicle_ids[old_index]

            self.vehicles[vehicle_id] = {
                "centroid": current_centroids[new_index],
                "vehicle_type": detections[new_index]["vehicle_type"],
                "confidence": detections[new_index]["confidence"],
                "box": detections[new_index]["box"]
            }

            self.disappeared[vehicle_id] = 0

            matched_vehicles.add(old_index)
            matched_detections.add(new_index)

        # Handle unmatched existing vehicles
        for old_index, vehicle_id in enumerate(vehicle_ids):

            if old_index not in matched_vehicles:
                self.disappeared[vehicle_id] += 1

                if self.disappeared[vehicle_id] > self.max_disappeared:
                    del self.vehicles[vehicle_id]
                    del self.disappeared[vehicle_id]

        # Register newly detected vehicles
        for new_index, detection in enumerate(detections):

            if new_index not in matched_detections:
                self.register(
                    detection,
                    current_centroids[new_index]
                )

        return self.get_results()

    def register(self, detection, centroid):

        vehicle_id = self.next_id
        self.next_id += 1

        self.vehicles[vehicle_id] = {
            "centroid": centroid,
            "vehicle_type": detection["vehicle_type"],
            "confidence": detection["confidence"],
            "box": detection["box"]
        }

        self.disappeared[vehicle_id] = 0

    def get_results(self):

        results = []

        for vehicle_id, vehicle in self.vehicles.items():

            results.append({
                "vehicle_id": vehicle_id,
                "vehicle_type": vehicle["vehicle_type"],
                "confidence": vehicle["confidence"],
                "box": vehicle["box"],
                "centroid": vehicle["centroid"]
            })

        return results
