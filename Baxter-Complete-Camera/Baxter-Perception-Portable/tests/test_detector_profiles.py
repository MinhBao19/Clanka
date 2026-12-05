"""Keep can aliases and competing classes compatible with the depth schema."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from clanka_perception.detector import ObjectDetector, _priority_predictor
from clanka_perception.crop_verifier import CupCanVerifier
from clanka_perception.schemas import Detection


ROOT = Path(__file__).resolve().parents[1]


class DetectorProfileTests(unittest.TestCase):
    @patch("clanka_perception.detector.CupCanVerifier", autospec=True)
    @patch("clanka_perception.detector.YOLOWorld")
    def test_aliases_share_size_calibration_and_lookalikes_are_excluded(self, yolo, verifier):
        verifier.return_value.refine.side_effect = lambda image, detections, proposals, threshold: detections
        verifier.return_value.find_red_can.return_value = None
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
                model.predict.return_value = [SimpleNamespace(names=dict(enumerate(labels)), boxes=boxes,
                                                              container_proposals=torch.empty(0, 8))]
                detections = detector.detect(np.zeros((400, 640, 3), dtype=np.uint8))
                self.assertEqual([d.label for d in detections], ["cup", "soda_can", "soda_can"])
                self.assertEqual(detections[1].bbox_xyxy, (101, 22, 121, 57))
                self.assertEqual(detections[1].height_px, 35)
                self.assertIs(model.predict.call_args.kwargs["predictor"], detector.predictor)

    def test_suppression_keeps_original_cups_and_recovers_cans_without_alias_duplicates(self):
        # Scores are ordered as paper cup, can, can alias, ignored lookalike.
        raw = torch.tensor([
            [30, 30, 20, 32, .80, 0, 0, 0],
            [30, 30, 20, 32, 0, .60, 0, 0],
            [30, 30, 20, 32, 0, 0, .55, 0],
            [90, 30, 20, 32, .55, 0, 0, 0],
            [90, 30, 20, 32, 0, .90, 0, 0],
            [150, 30, 20, 32, 0, .65, 0, 0],
            [150, 30, 20, 32, 0, 0, 0, .95],
        ]).T.unsqueeze(0)
        predictor_type = _priority_predictor([0], [1, 2], [3])
        predictor = predictor_type(overrides={"conf": .25, "iou": .5, "max_det": 300, "agnostic_nms": True})
        predictor.model = SimpleNamespace(end2end=False)
        with patch.object(predictor, "construct_results", side_effect=lambda rows, *_: rows):
            output, = predictor.postprocess(raw, None, [])
        self.assertEqual(output[:, 5].tolist(), [0, 1, 1])
        self.assertEqual(output[:, 0].tolist(), [20, 80, 20])
        self.assertAlmostEqual(float(output[-1, 4]), .60)

    def test_low_score_proposals_are_private_and_scaled_to_the_camera_image(self):
        # Network input is twice the camera resolution, with a weak can and a
        # stronger glass overlapping it, plus a strong independent paper cup.
        raw = torch.tensor([
            [80, 60, 32, 40, .02, .12, .08], [80, 60, 32, 40, .07, .11, .20],
            [160, 30, 20, 32, .80, .03, .02],
        ]).T.unsqueeze(0)
        predictor = _priority_predictor([0], [1], [2], [1])(
            overrides={"conf": .25, "iou": .5, "agnostic_nms": True})
        predictor.model = SimpleNamespace(end2end=False)
        def results(rows, *_):
            return [SimpleNamespace(boxes=row, orig_shape=(64, 96)) for row in rows]
        with patch.object(predictor, "construct_results", side_effect=results):
            result, = predictor.postprocess(raw, torch.empty(1, 3, 128, 192), [])
        self.assertEqual(result.boxes[:, 5].tolist(), [0])
        weak = result.container_proposals[1]
        self.assertEqual(weak[:4].tolist(), [32, 20, 48, 40])
        self.assertEqual(int(weak[5]), 2)
        torch.testing.assert_close(weak[6:], torch.tensor([.07, .11]))

    def test_crop_verification_corrects_a_cup_and_confirms_only_supported_cans(self):
        verifier = CupCanVerifier.__new__(CupCanVerifier)
        verifier.can_ids = {1}
        box = (8, 8, 32, 48)
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        detections = [Detection("soda_can", "beverage can", .53, box)]
        # xyxy, winning score and class, paper-cup score, best can score
        proposals = torch.tensor([
            [*box, .53, 1, .28, .53],
            [60, 8, 78, 40, .06, 1, .01, .06],
            [90, 8, 108, 40, .12, 1, .01, .12],
        ])
        with patch.object(verifier, "classify", return_value=[("cup", .91), ("soda_can", .97), ("bottle", .95)]):
            results = verifier.refine(image, detections, proposals, .25)
        self.assertEqual([(d.label, d.bbox_xyxy) for d in results],
                         [("cup", box), ("soda_can", (60, 8, 78, 40))])

        cup = Detection("cup", "paper cup", .75, box)
        with patch.object(verifier, "classify") as classify:
            self.assertEqual(verifier.refine(image, [cup], proposals[:1], .25), [cup])
            faint_logo = torch.tensor([[60, 8, 78, 40, .03, 1, .004, .03]])
            self.assertEqual(verifier.refine(image, [], faint_logo, .25), [])
            classify.assert_not_called()

    def test_red_region_requires_a_local_can_and_preserves_camera_coordinates(self):
        verifier = CupCanVerifier.__new__(CupCanVerifier)
        verifier.can_ids = {1}
        image = np.zeros((160, 240, 3), dtype=np.uint8)
        image[60:100, 165:185] = (10, 10, 205)
        def predict(crop, size):
            self.assertEqual(size, 256)
            y, x = np.where(crop[..., 2] > 200)
            proposals = torch.tensor([[x.min(), y.min(), x.max() + 1, y.max() + 1,
                                       .60, winning_class, .04, .60]])
            return SimpleNamespace(container_proposals=proposals, names=["paper cup", "beverage can", "bottle"])
        for winning_class in (0, 2):
            self.assertIsNone(verifier.find_red_can(image, [], predict, .25))
        winning_class = 1
        can = verifier.find_red_can(image, [], predict, .25)
        self.assertEqual(can.bbox_xyxy, (165, 60, 185, 100))
        self.assertEqual(can.label, "soda_can")
        # A bit of colored printing within an existing cup cannot seed another box.
        cup = Detection("cup", "paper cup", .88, (155, 51, 195, 112))
        with patch.object(verifier, "classify") as unused:
            self.assertIsNone(verifier.find_red_can(image, [cup], unused, .25))
            unused.assert_not_called()
