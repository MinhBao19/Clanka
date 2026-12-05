from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


# MediaPipe Hand landmark indices
WRIST = 0

THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4

INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8

MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12

RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16

PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20


class HandOrientationEstimator:
    """
    Estimate hand orientation from MediaPipe Hand Landmarker results.

    Orientation is derived from the palm geometry using:

        wrist
        index MCP
        middle MCP
        pinky MCP

    Output hand-local axes:

        x = wrist -> middle MCP
        y = pinky MCP -> index MCP
        z = palm normal

    The result is image-hand-relative unless transformed later into
    the canonical body frame.
    """

    def __init__(
        self,
        minimum_axis_length: float = 1e-5,
    ) -> None:

        self.minimum_axis_length = float(
            minimum_axis_length
        )

    def estimate(
        self,
        hand_result: Any,
    ) -> Dict[str, Any]:

        output = {
            "left": self._invalid(
                "not_detected"
            ),
            "right": self._invalid(
                "not_detected"
            ),
        }

        if hand_result is None:
            return output

        if not hand_result.hand_landmarks:
            return output

        for hand_index, landmarks in enumerate(
            hand_result.hand_landmarks
        ):

            world_landmarks = None

            if (
                hand_result.hand_world_landmarks
                and hand_index
                < len(
                    hand_result.hand_world_landmarks
                )
            ):
                world_landmarks = (
                    hand_result
                    .hand_world_landmarks[
                        hand_index
                    ]
                )

            side = self._get_handedness(
                hand_result,
                hand_index,
            )

            if side is None:
                continue

            orientation = (
                self._estimate_single_hand(
                    landmarks=landmarks,
                    world_landmarks=(
                        world_landmarks
                    ),
                )
            )

            output[
                side
            ] = orientation
        return output

    def _estimate_single_hand(
        self,
        landmarks,
        world_landmarks=None,
    ) -> Dict[str, Any]:

        points = np.asarray(
            [
                [
                    float(p.x),
                    float(p.y),
                    float(p.z),
                ]
                for p in landmarks
            ],
            dtype=np.float64,
        )

        world_points = None

        if world_landmarks is not None:

            world_points = np.asarray(
                [
                    [
                        float(p.x),
                        float(p.y),
                        float(p.z),
                    ]
                    for p in world_landmarks
                ],
                dtype=np.float64,
            )

        wrist = points[
            WRIST
        ]

        index_mcp = points[
            INDEX_MCP
        ]

        middle_mcp = points[
            MIDDLE_MCP
        ]

        pinky_mcp = points[
            PINKY_MCP
        ]

        # ---------------------------------------------
        # Finger / hand-forward axis
        # ---------------------------------------------

        forward = self._normalise(
            middle_mcp
            - wrist
        )

        if forward is None:
            return self._invalid(
                "degenerate_forward"
            )

        # ---------------------------------------------
        # Across-palm axis
        #
        # pinky -> index points toward thumb side
        # for the same hand.
        # ---------------------------------------------

        across = (
            index_mcp
            - pinky_mcp
        )

        # Remove any component in the forward direction.
        across = (
            across
            - np.dot(
                across,
                forward,
            )
            * forward
        )

        across = self._normalise(
            across
        )

        if across is None:
            return self._invalid(
                "degenerate_across"
            )

        # ---------------------------------------------
        # Palm normal
        # ---------------------------------------------

        palm_normal = self._normalise(
            np.cross(
                forward,
                across,
            )
        )

        if palm_normal is None:
            return self._invalid(
                "degenerate_normal"
            )

        # Rebuild across to ensure true orthogonality.
        across = self._normalise(
            np.cross(
                palm_normal,
                forward,
            )
        )

        rotation = np.column_stack(
            (
                forward,
                across,
                palm_normal,
            )
        )

        quaternion = (
            self._rotation_matrix_to_quaternion(
                rotation
            )
        )

        return {
            "valid": True,

            "image_positions":
                points.tolist(),

            "forward":
                forward.tolist(),

            "across":
                across.tolist(),

            "palm_normal":
                palm_normal.tolist(),

            "rotation_matrix":
                rotation.tolist(),

            "quaternion": {
                "x": float(
                    quaternion[0]
                ),
                "y": float(
                    quaternion[1]
                ),
                "z": float(
                    quaternion[2]
                ),
                "w": float(
                    quaternion[3]
                ),
            },

            "approximate": False,

            "source":
                "mediapipe_hand_landmarker",

            "world_positions": (
                world_points.tolist()
                if world_points is not None
                else None
            ),

            "image_positions": points.tolist(),
        }

    @staticmethod
    def _get_handedness(
        hand_result: Any,
        hand_index: int,
    ) -> Optional[str]:

        if (
            not hand_result.handedness
            or hand_index
            >= len(
                hand_result.handedness
            )
        ):
            return None

        categories = (
            hand_result.handedness[
                hand_index
            ]
        )

        if not categories:
            return None

        label = str(
            categories[0].category_name
        ).lower()

        if label == "left":
            return "left"

        if label == "right":
            return "right"

        return None

    def _normalise(
        self,
        vector: np.ndarray,
    ) -> Optional[np.ndarray]:

        magnitude = float(
            np.linalg.norm(
                vector
            )
        )

        if (
            magnitude
            < self.minimum_axis_length
        ):
            return None

        return (
            vector
            / magnitude
        )

    @staticmethod
    def _invalid(
        reason: str,
    ) -> Dict[str, Any]:

        return {
            "valid": False,
            "image_positions": None,
            "forward": None,
            "across": None,
            "palm_normal": None,
            "rotation_matrix": None,
            "quaternion": None,
            "source": (
                "mediapipe_hand_landmarker"
            ),
            "reason": reason,
        }

    @staticmethod
    def _rotation_matrix_to_quaternion(
        matrix: np.ndarray,
    ) -> np.ndarray:

        trace = (
            matrix[0, 0]
            + matrix[1, 1]
            + matrix[2, 2]
        )

        if trace > 0.0:

            s = np.sqrt(
                trace + 1.0
            ) * 2.0

            w = 0.25 * s

            x = (
                matrix[2, 1]
                - matrix[1, 2]
            ) / s

            y = (
                matrix[0, 2]
                - matrix[2, 0]
            ) / s

            z = (
                matrix[1, 0]
                - matrix[0, 1]
            ) / s

        elif (
            matrix[0, 0]
            > matrix[1, 1]
            and matrix[0, 0]
            > matrix[2, 2]
        ):

            s = np.sqrt(
                1.0
                + matrix[0, 0]
                - matrix[1, 1]
                - matrix[2, 2]
            ) * 2.0

            w = (
                matrix[2, 1]
                - matrix[1, 2]
            ) / s

            x = 0.25 * s

            y = (
                matrix[0, 1]
                + matrix[1, 0]
            ) / s

            z = (
                matrix[0, 2]
                + matrix[2, 0]
            ) / s

        elif (
            matrix[1, 1]
            > matrix[2, 2]
        ):

            s = np.sqrt(
                1.0
                + matrix[1, 1]
                - matrix[0, 0]
                - matrix[2, 2]
            ) * 2.0

            w = (
                matrix[0, 2]
                - matrix[2, 0]
            ) / s

            x = (
                matrix[0, 1]
                + matrix[1, 0]
            ) / s

            y = 0.25 * s

            z = (
                matrix[1, 2]
                + matrix[2, 1]
            ) / s

        else:

            s = np.sqrt(
                1.0
                + matrix[2, 2]
                - matrix[0, 0]
                - matrix[1, 1]
            ) * 2.0

            w = (
                matrix[1, 0]
                - matrix[0, 1]
            ) / s

            x = (
                matrix[0, 2]
                + matrix[2, 0]
            ) / s

            y = (
                matrix[1, 2]
                + matrix[2, 1]
            ) / s

            z = 0.25 * s

        quaternion = np.asarray(
            [
                x,
                y,
                z,
                w,
            ],
            dtype=np.float64,
        )

        magnitude = float(
            np.linalg.norm(
                quaternion
            )
        )

        if magnitude > 1e-8:
            quaternion /= magnitude

        return quaternion