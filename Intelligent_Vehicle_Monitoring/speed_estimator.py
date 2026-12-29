
class SpeedEstimator:

    def __init__(self, line_a_ratio=0.35, line_b_ratio=0.65):
        self.line_a_ratio = line_a_ratio
        self.line_b_ratio = line_b_ratio

        self.previous_positions = {}
        self.first_crossings = {}
        self.completed_crossings = {}

    def update(self, vehicle_id, centroid, frame_width, frame_number, fps):

        if fps <= 0:
            return None

        current_x = centroid[0]
        previous_x = self.previous_positions.get(vehicle_id)

        self.previous_positions[vehicle_id] = current_x

        if previous_x is None:
            return None

        line_a = int(frame_width * self.line_a_ratio)
        line_b = int(frame_width * self.line_b_ratio)

        # Find which lines were crossed between the two frames
        crossings = []

        for line_name, line_x in [
            ("A", line_a),
            ("B", line_b)
        ]:
            if min(previous_x, current_x) < line_x <= max(previous_x, current_x):
                fraction = (
                    (line_x - previous_x) /
                    (current_x - previous_x)
                )

                crossing_frame = (
                    frame_number - 1 + fraction
                )

                crossing_time = crossing_frame / fps

                crossings.append(
                    (crossing_time, line_name)
                )

        # Process crossings in the order they occurred
        crossings.sort()

        for crossing_time, line_name in crossings:

            if vehicle_id in self.completed_crossings:
                break

            if vehicle_id not in self.first_crossings:

                self.first_crossings[vehicle_id] = {
                    "line": line_name,
                    "time": crossing_time
                }

            else:

                first = self.first_crossings[vehicle_id]

                if first["line"] != line_name:

                    elapsed = abs(
                        crossing_time - first["time"]
                    )

                    if elapsed > 0:

                        result = {
                            "vehicle_id": vehicle_id,
                            "first_line": first["line"],
                            "second_line": line_name,
                            "elapsed_seconds": round(elapsed, 3)
                        }

                        self.completed_crossings[vehicle_id] = result

                        return result

        return None
