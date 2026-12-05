import time
from copy import deepcopy


class MockPerception:

    SCENARIOS = {
        "normal": {
            "soda_can": [0.45, 0.18],
            "cup": [0.65, -0.18]
        },
        "swapped": {
            "soda_can": [0.65, -0.18],
            "cup": [0.45, 0.18]
        },
        "missing_can": {
            "cup": [0.65, -0.18]
        },
        "missing_cup": {
            "soda_can": [0.45, 0.18]
        },
        "empty": {},
        "out_of_reach": {
            "soda_can": [1.20, 0.18],
            "cup": [0.65, -0.18]
        }
    }

    DIMENSIONS = {
        "soda_can": {
            "height_m": 0.135,
            "diameter_m": 0.053
        },
        "cup": {
            "height_m": 0.080,
            "diameter_m": 0.070
        }
    }

    def __init__(
        self,
        scenario="normal",
        table_height_m=0.0
    ):
        self.set_scenario(scenario)
        self.table_height_m = table_height_m

        self.frame_id = 0
        self.running = False
        self.latest_observation = None

    def set_scenario(self, scenario):

        if scenario not in self.SCENARIOS:
            raise ValueError(
                f"Unknown scenario: {scenario}"
            )

        self.scenario = scenario

    def start(self):
        self.running = True

    def stop(self):
        self.running = False
        self.latest_observation = None

    def update(self):

        if not self.running:
            raise RuntimeError(
                "Mock perception is not running"
            )

        self.frame_id += 1
        timestamp = time.time()

        objects = []

        positions = self.SCENARIOS[
            self.scenario
        ]

        for label, xy in positions.items():

            x, y = xy
            dimensions = deepcopy(
                self.DIMENSIONS[label]
            )

            height = dimensions["height_m"]
            base_z = self.table_height_m

            obj = {
                "id": f"{label}_1",
                "label": label,
                "confidence": 1.0,
                "visible": True,
                "timestamp": timestamp,

                "bbox_xyxy": None,
                "center_px": None,

                "dimensions": dimensions,

                "base_position_m": [
                    x, y, base_z
                ],

                "center_position_m": [
                    x, y, base_z + height / 2
                ],

                "top_center_m": [
                    x, y, base_z + height
                ],

                "opening_center_m": (
                    [x, y, base_z + height]
                    if label == "cup"
                    else None
                ),

                "depth_m": None,
                "distance_m": None,
                "camera_position_m": None,
                "depth_valid": False,

                "coordinate_frame": "baxter_base",

                "position_valid": True,
                "simulated": True,
                "execution_allowed": False
            }

            objects.append(obj)

        observation = {
            "schema_version": "0.4",
            "source": "mock",
            "simulated": True,
            "execution_allowed": False,
            "scenario": self.scenario,

            "camera_id": "mock_camera",
            "timestamp": timestamp,
            "frame_id": self.frame_id,

            "coordinate_frame": "baxter_base",
            "position_units": "metres",
            "image_units": "pixels",

            "calibration_loaded": False,
            "position_valid": True,
            "objects": objects
        }

        self.latest_observation = observation

        return observation

    def get_latest_observation(self):
        return self.latest_observation