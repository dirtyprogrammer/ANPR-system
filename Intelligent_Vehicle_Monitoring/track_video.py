
import cv2
from pathlib import Path

from vehicle_detector import VehicleDetector
from vehicle_tracker import VehicleTracker


# File paths
BASE_DIR = Path(__file__).parent
VIDEO_PATH = BASE_DIR / "vehicle_tracking_test.mp4"
OUTPUT_PATH = BASE_DIR / "vehicle_tracking_result.mp4"


def main():

    if not VIDEO_PATH.exists():
        print("ERROR: Sample video not found.")
        return

    print("Loading vehicle detector...")
    detector = VehicleDetector(confidence_threshold=0.40)

    print("Initializing vehicle tracker...")
    tracker = VehicleTracker(
        max_disappeared=15,
        max_distance=100
    )

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        print("ERROR: Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(OUTPUT_PATH),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        print("ERROR: Could not create output video.")
        cap.release()
        return

    frame_number = 0
    total_detections = 0
    vehicle_ids_seen = set()

    print("\nStarting vehicle tracking...\n")

    try:
        while True:

            success, frame = cap.read()

            if not success:
                break

            # Detect vehicles
            detections = detector.detect(frame)

            # Assign and update vehicle IDs
            tracked_vehicles = tracker.update(detections)

            total_detections += len(detections)

            # Draw tracked vehicles
            for vehicle in tracked_vehicles:

                vehicle_id = vehicle["vehicle_id"]
                vehicle_type = vehicle["vehicle_type"]
                confidence = vehicle["confidence"]

                x1, y1, x2, y2 = vehicle["box"]

                vehicle_ids_seen.add(vehicle_id)

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                label = (
                    f"ID {vehicle_id} | "
                    f"{vehicle_type} | {confidence:.2f}"
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                cx, cy = vehicle["centroid"]

                cv2.circle(
                    frame,
                    (cx, cy),
                    4,
                    (0, 0, 255),
                    -1
                )

            # Add frame information
            cv2.putText(
                frame,
                f"Frame: {frame_number}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            writer.write(frame)

            frame_number += 1

            if frame_number % 30 == 0:
                print(
                    f"Processed {frame_number}/{total_frames} frames | "
                    f"Unique IDs: {len(vehicle_ids_seen)}"
                )

    finally:
        cap.release()
        writer.release()

    print("\n========== TRACKING SUMMARY ==========")
    print("Frames processed:", frame_number)
    print("Total vehicle detections:", total_detections)
    print("Unique vehicle IDs:", len(vehicle_ids_seen))
    print("Output saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
