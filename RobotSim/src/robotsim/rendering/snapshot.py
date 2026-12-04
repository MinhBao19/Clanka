from dataclasses import dataclass
from math import isfinite

import numpy as np

from .assets import BinaryArray
from .exceptions import RenderingError


@dataclass(frozen=True, slots=True)
class RenderingSnapshot:

    scene_revision: str

    simulation_time: float
    step_count: int

    status: str

    body_positions: BinaryArray
    body_orientations: BinaryArray

    @property
    def body_count(self) -> int:
        return self.body_positions.shape[0]

    @property
    def byte_count(self) -> int:

        return (
            self.body_positions.byte_count
            + self.body_orientations.byte_count
        )

    def get_body_position(
        self,
        body_id: int,
    ) -> tuple[float, float, float]:

        self._validate_body_id(body_id)

        return tuple(
            float(value)
            for value in
            self.body_positions.to_numpy()[body_id]
        )

    def get_body_orientation(
        self,
        body_id: int,
    ) -> tuple[float, float, float, float]:

        self._validate_body_id(body_id)

        return tuple(
            float(value)
            for value in
            self.body_orientations.to_numpy()[body_id]
        )

    def _validate_body_id(
        self,
        body_id: int,
    ):

        if not 0 <= body_id < self.body_count:

            raise KeyError(
                f"Unknown body ID: {body_id}"
            )

    def packed_transforms(self) -> BinaryArray:
        """
        Return an interleaved array containing:

        [x, y, z, qx, qy, qz, qw]

        for every body in global body-ID order.
        """

        transforms = np.empty(
            (self.body_count, 7),
            dtype="<f4",
        )

        transforms[:, :3] = (
            self.body_positions.to_numpy()
        )

        transforms[:, 3:] = (
            self.body_orientations.to_numpy()
        )

        return BinaryArray.from_array(
            transforms
        )


def create_rendering_snapshot(
    *,
    scene_revision: str,
    simulation_time: float,
    step_count: int,
    status: str,
    body_positions,
    body_orientations,
) -> RenderingSnapshot:

    if not scene_revision:

        raise RenderingError(
            "Scene revision must not be empty"
        )

    if (
        not isfinite(simulation_time)
        or simulation_time < 0.0
    ):

        raise RenderingError(
            "Invalid simulation time"
        )

    if (
        isinstance(step_count, bool)
        or not isinstance(step_count, int)
        or step_count < 0
    ):

        raise RenderingError(
            "Invalid simulation step count"
        )

    positions = np.asarray(
        body_positions,
        dtype=np.float64,
    )

    orientations = np.asarray(
        body_orientations,
        dtype=np.float64,
    )

    if (
        positions.ndim != 2
        or positions.shape[1] != 3
    ):

        raise RenderingError(
            "Body positions must have shape (N, 3)"
        )

    if (
        orientations.ndim != 2
        or orientations.shape[1] != 4
    ):

        raise RenderingError(
            "Body orientations must have shape (N, 4)"
        )

    if (
        positions.shape[0]
        != orientations.shape[0]
    ):

        raise RenderingError(
            "Position and orientation counts differ"
        )

    if not np.all(np.isfinite(positions)):

        raise RenderingError(
            "Non-finite body positions"
        )

    if not np.all(np.isfinite(orientations)):

        raise RenderingError(
            "Non-finite body orientations"
        )

    norms = np.linalg.norm(
        orientations,
        axis=1,
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1e-5,
        rtol=0.0,
    ):

        raise RenderingError(
            "Body orientations must be unit quaternions"
        )

    positions = positions.astype("<f4")

    orientations = orientations.astype("<f4")

    if not np.all(np.isfinite(positions)):

        raise RenderingError(
            "Body positions exceed float32 range"
        )

    return RenderingSnapshot(

        scene_revision=scene_revision,

        simulation_time=float(
            simulation_time
        ),

        step_count=step_count,

        status=status,

        body_positions=BinaryArray.from_array(
            positions
        ),

        body_orientations=BinaryArray.from_array(
            orientations
        ),
    )
