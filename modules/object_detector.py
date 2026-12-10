"""YOLO object detection for simulation camera frames."""

from pathlib import Path

import numpy as np


class YoloObjectDetector:
    def __init__(self, model_path, confidence=0.25, image_size=640):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"YOLO model file not found: {model_path}")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        if image_size <= 0:
            raise ValueError("image_size must be positive.")

        from ultralytics import YOLO

        self.model = YOLO(str(model_path))
        self.confidence = confidence
        self.image_size = image_size
        self.model_path = str(model_path.resolve())

    def detect(self, frame):
        image = np.asarray(frame)
        if image.dtype != np.uint8 or image.size == 0:
            raise ValueError("Frame must be a non-empty uint8 image.")
        if image.ndim == 2:
            image = np.repeat(image[:, :, None], 3, axis=2)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Frame must be grayscale or RGB.")

        # Ultralytics interprets NumPy images as BGR.
        image = np.ascontiguousarray(image[:, :, ::-1])
        results = self.model.predict(
            source=image,
            conf=self.confidence,
            imgsz=self.image_size,
            verbose=False,
        )
        if not results:
            raise RuntimeError("YOLO returned no result for a camera frame.")

        result = results[0]
        if result.boxes is None:
            return []

        detections = []
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            detections.append({
                "class_id": class_id,
                "class_name": result.names[class_id],
                "confidence": float(box.conf[0].item()),
                "bbox_xyxy": [float(value) for value in box.xyxy[0].tolist()],
            })
        return detections
