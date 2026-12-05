"""Keep can aliases and competing classes compatible with the depth schema."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from clanka_perception.detector import ObjectDetector


ROOT = Path(__file__).resolve().parents[1]


class DetectorProfileTests(unittest.TestCase):
    @patch("clanka_perception.detector.YOLOWorld")
    def test_aliases_share_size_calibration_and_lookalikes_are_excluded(self, yolo):
        for profile in ("config", "profiles/baxter", "profiles/webcam"):
            with self.subTest(profile=profile):
                config = yaml.safe_load((ROOT / profile / "detector.yaml").read_text())["detector"]
                detector = ObjectDetector.from_config({**config, "device": "cpu"})
                labels = config["classes"]
                boxes = SimpleNamespace(
                    cls=torch.tensor([labels.index(name) for name in
                                      ("aluminum drink can", "drinking glass", "paper cup", "beverage can")]),
                    xyxy=torch.tensor([[101, 22, 121, 57], [200, 100, 220, 150],
                                       [300, 50, 320, 97], [24, 42, 44, 72]]),
                    conf=torch.tensor([.8, .9, .7, .6]),
                )
                model = yolo.return_value
                model.predict.return_value = [SimpleNamespace(names=dict(enumerate(labels)), boxes=boxes)]
                detections = detector.detect(np.zeros((400, 640, 3), dtype=np.uint8))
                self.assertEqual([d.label for d in detections], ["soda_can", "cup", "soda_can"])
                self.assertEqual(detections[0].bbox_xyxy, (101, 22, 121, 57))
                self.assertEqual(detections[0].height_px, 35)
                self.assertTrue(model.predict.call_args.kwargs["agnostic_nms"])
