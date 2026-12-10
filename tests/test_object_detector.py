import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from modules.object_detector import YoloObjectDetector


class FakeBox:
    cls = np.array([3.0])
    conf = np.array([0.875])
    xyxy = np.array([[10.0, 20.0, 100.0, 120.0]])


class FakeModel:
    names = {3: "target"}

    def __init__(self):
        self.source = None
        self.options = None

    def predict(self, **kwargs):
        self.source = kwargs["source"]
        self.options = kwargs
        return [types.SimpleNamespace(boxes=[FakeBox()], names=self.names)]


class ObjectDetectorTests(unittest.TestCase):
    def test_detects_and_serializes_class_and_box_values(self):
        model = FakeModel()
        fake_ultralytics = types.SimpleNamespace(YOLO=lambda _path: model)

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "best.pt"
            model_path.touch()
            with patch.dict(sys.modules, {"ultralytics": fake_ultralytics}):
                detector = YoloObjectDetector(model_path, confidence=0.4, image_size=320)
                rgb_frame = np.zeros((2, 3, 3), dtype=np.uint8)
                rgb_frame[0, 0] = [10, 20, 30]
                detections = detector.detect(rgb_frame)

        self.assertEqual(model.source[0, 0].tolist(), [30, 20, 10])
        self.assertEqual(model.options["conf"], 0.4)
        self.assertEqual(model.options["imgsz"], 320)
        self.assertEqual(detections, [{
            "class_id": 3,
            "class_name": "target",
            "confidence": 0.875,
            "bbox_xyxy": [10.0, 20.0, 100.0, 120.0],
        }])


if __name__ == "__main__":
    unittest.main()
