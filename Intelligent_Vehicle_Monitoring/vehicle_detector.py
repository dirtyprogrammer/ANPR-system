
import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path


MODEL_PATH = Path(__file__).parent / "models" / "vehicle_yolov8n.onnx"

# COCO vehicle classes
VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}


class VehicleDetector:

    def __init__(self, confidence_threshold=0.40):
        self.confidence_threshold = confidence_threshold

        self.session = ort.InferenceSession(
            str(MODEL_PATH),
            providers=["CPUExecutionProvider"]
        )

        self.input_name = self.session.get_inputs()[0].name

    def detect(self, frame):
        original_height, original_width = frame.shape[:2]

        # Resize frame to 640 x 640
        resized = cv2.resize(frame, (640, 640))

        # Convert BGR to RGB and normalize
        image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0

        # Convert HWC to NCHW
        image = np.transpose(image, (2, 0, 1))
        image = np.expand_dims(image, axis=0)

        # Run ONNX inference
        output = self.session.run(
            None,
            {self.input_name: image}
        )[0]

        predictions = output[0].T

        boxes = []
        scores = []
        class_ids = []

        scale_x = original_width / 640
        scale_y = original_height / 640

        for prediction in predictions:
            class_scores = prediction[4:]
            class_id = int(np.argmax(class_scores))
            score = float(class_scores[class_id])

            if class_id not in VEHICLE_CLASSES:
                continue

            if score < self.confidence_threshold:
                continue

            cx, cy, width, height = prediction[:4]

            x1 = int((cx - width / 2) * scale_x)
            y1 = int((cy - height / 2) * scale_y)
            x2 = int((cx + width / 2) * scale_x)
            y2 = int((cy + height / 2) * scale_y)

            x1 = max(0, min(x1, original_width - 1))
            y1 = max(0, min(y1, original_height - 1))
            x2 = max(0, min(x2, original_width - 1))
            y2 = max(0, min(y2, original_height - 1))

            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(score)
            class_ids.append(class_id)

        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            self.confidence_threshold,
            0.45
        )

        detections = []

        if len(indices) > 0:
            for index in np.array(indices).flatten():
                x, y, w, h = boxes[index]
                class_id = class_ids[index]

                detections.append({
                    "vehicle_type": VEHICLE_CLASSES[class_id],
                    "confidence": round(scores[index], 3),
                    "box": (x, y, x + w, y + h)
                })

        return detections
