"""Synthetic scene renderer: textured boxes with ArUco marker faces.

A pure-numpy software renderer: builds a small scene of cuboid objects, each
carrying a unique ArUco (DICT_6X6_50) marker on its +Z face, and renders them
with a pinhole camera model using painter ordering (far-to-near fillPoly).
No OpenGL/MuJoCo required. Provides per-object ground-truth poses for tests
and pipeline validation.

Conventions
-----------
- Object frame: box centre at origin, marker on the +Z face, marker oriented
  so its "up" (top row) points along -Y of the object frame.
- Camera frame: OpenCV convention (+X right, +Y down, +Z forward).
- ``camera_pose`` is a camera-from-world 4x4 transform:
  ``p_cam = R_cw @ p_world + t_cw``.
- ArUco corner order everywhere is OpenCV's: top-left, top-right,
  bottom-right, bottom-left in image space.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import cv2.aruco as aruco_mod
import numpy as np
from scipy.spatial.transform import Rotation

from .types import CameraIntrinsics, ObjectPose

MARKER_DICT = aruco_mod.DICT_6X6_50
TEXTURE_RESOLUTION = 256
TEXTURE_BORDER = 8
MARKER_FRACTION = 0.8  # marker occupies 80% of the face's central square


def _quad_aruco_order(uv: np.ndarray) -> np.ndarray:
    """Order 4 projected quad corners as TL, TR, BR, BL by image geometry."""
    idx = np.argsort(uv[:, 1])
    top2 = uv[idx[:2]]
    bot2 = uv[idx[2:]]
    tl, tr = top2[np.argsort(top2[:, 0])]
    bl, br = bot2[np.argsort(bot2[:, 0])]
    return np.array([tl, tr, br, bl])


def _needs_mirror(quad: np.ndarray) -> bool:
    """True if mapping an upright texture onto quad flips handedness.

    Evaluated via the sign of the cross product (TR-TL) x (BL-TL): a positive
    z (counter-clockwise in image coords with y down... computed as standard
    2D cross) means the texture projects normally; negative means the quad is
    seen mirrored and the texture must be flipped horizontally.
    """
    v1 = quad[1] - quad[0]  # TL -> TR
    v2 = quad[3] - quad[0]  # TL -> BL
    return float(v1[0] * v2[1] - v1[1] * v2[0]) < 0


def rotation_rpy_rad(rpy) -> np.ndarray:
    """Euler xyz (radians) -> 3x3 rotation matrix."""
    return Rotation.from_euler("xyz", np.asarray(rpy, dtype=np.float64)).as_matrix()


@dataclass(frozen=True, slots=True)
class SceneObject:
    """A cuboid scene object with an ArUco marker on its +Z face."""

    marker_id: int
    object_class: str
    size: tuple[float, float, float]  # extent (x, y, z) in metres
    world_pose: np.ndarray  # 4x4, object-frame -> world: p_w = R @ p_o + t
    color_bgr: tuple[int, int, int] = (120, 120, 120)

    @property
    def object_id(self) -> str:
        return f"{self.object_class}_{self.marker_id}"


class SyntheticScene:
    """Scene of ArUco-faced boxes, renderable from arbitrary camera poses."""

    def __init__(
        self,
        objects: list[SceneObject] | None = None,
        intrinsics: CameraIntrinsics | None = None,
        background_bgr: tuple[int, int, int] = (235, 235, 225),
        noise_std: float = 0.0,
        rng_seed: int | None = None,
    ):
        self.objects: list[SceneObject] = list(objects or [])
        self.intrinsics = (
            intrinsics
            if intrinsics is not None
            else CameraIntrinsics(width=640, height=480, fx=550.0, fy=550.0,
                                  cx=320.0, cy=240.0)
        )
        self.background = background_bgr
        self.noise_std = float(noise_std)
        self._rng = np.random.default_rng(rng_seed)
        self._dict = aruco_mod.getPredefinedDictionary(MARKER_DICT)
        self._marker_textures: dict[int, np.ndarray] = {}
        self._build_marker_faces()

    # -- construction helpers -------------------------------------------------

    def add_box(
        self,
        marker_id: int,
        object_class: str,
        position: tuple[float, float, float],
        rotation_rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0),
        size: tuple[float, float, float] = (0.06, 0.10, 0.12),
        color_bgr: tuple[int, int, int] = (120, 120, 120),
    ) -> SceneObject:
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler(
            "xyz", np.asarray(rotation_rpy_rad, dtype=np.float64)
        ).as_matrix()
        pose[:3, 3] = position
        obj = SceneObject(marker_id, object_class, size, pose, color_bgr)
        self.objects.append(obj)
        self._build_marker_face(obj)
        return obj

    def _build_marker_face(self, obj: SceneObject) -> None:
        """Texture tile whose CENTRAL MARKER_FRACTION square is the marker.

        The tile's outer border is a white quiet zone, so when the tile is
        warped across the full +Z face the marker itself covers exactly
        ``marker_side`` = min(sx, sy) * MARKER_FRACTION, matching the 3D
        marker-corner model used by PnP (:meth:`marker_corners_3d`).
        """
        res = TEXTURE_RESOLUTION
        sx, sy, _ = obj.size
        marker_side = min(sx, sy) * MARKER_FRACTION
        marker_width = max(1, round(res * marker_side / sx))
        marker_height = max(1, round(res * marker_side / sy))
        # ArUco markers need >= 1px white border; MARKER_FRACTION=0.8 of a
        # face with a white quiet zone already satisfies that.
        marker = aruco_mod.generateImageMarker(self._dict, obj.marker_id, max(marker_width, marker_height))
        marker = cv2.resize(marker, (marker_width, marker_height), interpolation=cv2.INTER_NEAREST)
        tile = np.full((res, res, 3), 255, np.uint8)
        left = (res - marker_width) // 2
        top = (res - marker_height) // 2
        tile[top:top + marker_height, left:left + marker_width] = cv2.cvtColor(
            marker, cv2.COLOR_GRAY2BGR
        )
        self._marker_textures[obj.marker_id] = tile

    def _full_texture_quad(self, obj: SceneObject) -> np.ndarray:
        """Source quad covering the whole texture tile, TL/TR/BR/BL order."""
        tex = self._marker_textures[obj.marker_id]
        h, w = tex.shape[:2]
        return np.array(
            [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32
        )

    def _build_marker_faces(self) -> None:
        for obj in self.objects:
            self._build_marker_face(obj)

    # -- geometry --------------------------------------------------------------

    @staticmethod
    def box_corners(size: tuple[float, float, float]) -> np.ndarray:
        """Eight box corners in the object frame, (8, 3).

        Ordering: index = 4*z_bin + 2*y_bin + x_bin with -/+ bins.
        Corner 7 (+=,+=,+=) etc. Face index 1 is the +Z face.
        """
        hx, hy, hz = (s / 2.0 for s in size)
        xs = (-hx, hx)
        ys = (-hy, hy)
        zs = (-hz, hz)
        return np.array(
            [
                [x, y, z]
                for z in zs
                for y in ys
                for x in xs
            ],
            dtype=np.float64,
        )

    # z-major ordering: indices 0-3 are z=-hz, 4-7 are z=+hz.
    # Faces (as quad vertex-index lists, outward-facing, CCW from outside):
    BACK_FACE = (0, 1, 3, 2)    # z = -hz
    FRONT_FACE = (4, 5, 7, 6)   # z = +hz  <- MARKER FACE
    LEFT_FACE = (0, 2, 6, 4)    # x = -hx
    RIGHT_FACE = (1, 3, 7, 5)   # x = +hx
    BOTTOM_FACE = (0, 4, 5, 1)  # y = -hy
    TOP_FACE = (2, 6, 7, 3)     # y = +hy

    @classmethod
    def box_faces(cls) -> tuple[tuple[int, int, int, int], ...]:
        """All six faces; index 1 (FRONT_FACE) carries the marker."""
        return (
            cls.BACK_FACE,
            cls.FRONT_FACE,
            cls.LEFT_FACE,
            cls.RIGHT_FACE,
            cls.BOTTOM_FACE,
            cls.TOP_FACE,
        )

    # -- marker geometry for PnP ----------------------------------------------

    def marker_side(self, marker_id: int) -> float:
        """Side length (m) of the square marker on the +Z face."""
        for obj in self.objects:
            if obj.marker_id == marker_id:
                return min(obj.size[0], obj.size[1]) * MARKER_FRACTION
        raise KeyError(f"no scene object with marker_id={marker_id}")

    def marker_half_size(self, marker_id: int) -> float:
        return self.marker_side(marker_id) / 2.0

    def marker_corners_3d(self, marker_id: int) -> np.ndarray:
        """3D marker-corner coordinates in the OBJECT frame, (4, 3).

        OpenCV ArUco corner order: top-left, top-right, bottom-right,
        bottom-left of the marker as viewed from OUTSIDE the box, looking
        along the -Z axis at the +Z face. In that external view, the
        viewer's right is the object's -X, and the viewer's down is the
        object's +Y (matches the mirrored texture used for rendering):
        TL = (+h, -h), TR = (-h, -h), BR = (-h, +h), BL = (+h, +h).
        """
        half = self.marker_half_size(marker_id)
        z_face = None
        for obj in self.objects:
            if obj.marker_id == marker_id:
                z_face = obj.size[2] / 2.0
                break
        if z_face is None:
            raise KeyError(f"no scene object with marker_id={marker_id}")
        return np.array(
            [
                [+half, -half, z_face],  # top-left (external view)
                [-half, -half, z_face],  # top-right
                [-half, +half, z_face],  # bottom-right
                [+half, +half, z_face],  # bottom-left
            ],
            dtype=np.float64,
        )

    # -- rendering --------------------------------------------------------------

    def render(
        self, camera_pose: np.ndarray
    ) -> tuple[np.ndarray, dict[str, ObjectPose]]:
        """Render the scene from ``camera_pose`` (camera-from-world 4x4).

        Returns ``(image HxWx3 BGR uint8, gt_poses object_id -> ObjectPose)``.
        Poses are the camera-from-object transforms expressed in the camera
        frame (OpenCV convention).
        """
        k = self.intrinsics.matrix
        h, w = self.intrinsics.height, self.intrinsics.width

        image = np.empty((h, w, 3), np.uint8)
        image[..., :] = self.background

        faces: list[tuple[float, np.ndarray, int, SceneObject]] = []
        gt_poses: dict[str, ObjectPose] = {}

        for obj in self.objects:
            corners_obj = self.box_corners(obj.size)
            pose = camera_pose @ obj.world_pose
            size_x, size_y, size_z = np.ptp(corners_obj, axis=0).tolist()
            gt_poses[obj.object_id] = ObjectPose(
                object_id=obj.object_id,
                object_class=obj.object_class,
                position=pose[:3, 3],
                rotation=pose[:3, :3],
                source="ground_truth",
                size_m=(size_x, size_y, size_z),
                size_source="mesh_bounds",
            )
            corners_cam = corners_obj @ pose[:3, :3].T + pose[:3, 3]

            if np.any(corners_cam[:, 2] <= 1e-6):
                # Part of the object is behind the near plane: skip it.
                continue

            uvw = corners_cam @ k.T  # (8, 3)
            uv = uvw[:, :2] / uvw[:, 2:3]

            for fi, face in enumerate(self.box_faces()):
                idx = list(face)
                pts = uv[idx]
                depths = corners_cam[idx, 2]
                faces.append((float(depths.mean()), pts, fi, obj))

        # Painter's algorithm: farthest faces first.
        faces.sort(key=lambda f: -f[0])

        for _depth, pts, face_idx, obj in faces:
            pts_i = np.round(pts).astype(np.int32)
            if face_idx == 1 and obj.marker_id in self._marker_textures:
                # Paint the face white first (quiet zone for the marker),
                # then the marker quad on top.
                cv2.fillPoly(image, [pts_i], (255, 255, 255))
                quad = self.project_full_face_uv(obj, camera_pose)
                flipped = _needs_mirror(quad)
                warped = self._rasterize_marker_quad(
                    obj, quad, self._full_texture_quad(obj), flip=flipped
                )
                region = cv2.fillPoly(
                    np.zeros((h, w), np.uint8), [quad.round().astype(np.int32)], 1
                ).astype(bool)
                image[region] = warped[region]
            else:
                cv2.fillPoly(image, [pts_i], obj.color_bgr)

        if self.noise_std > 0:
            noise = self._rng.normal(0.0, self.noise_std, image.shape)
            image = np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)

        return image, gt_poses

    def _rasterize_marker_quad(
        self, obj: SceneObject, quad_uv: np.ndarray, src_quad: np.ndarray, flip: bool = False
    ) -> np.ndarray:
        """Full-canvas image with a texture region warped onto the face quad.

        ``quad_uv`` are the four projected FACE corners in ArUco order
        (top-left, top-right, bottom-right, bottom-left as seen by the
        camera). ``src_quad`` is the matching source region in texture pixel
        coordinates. When ``flip`` is true, the texture is mirrored
        horizontally (the face is being viewed from behind its own +Z axis).
        """
        h, w = self.intrinsics.height, self.intrinsics.width
        src = src_quad.astype(np.float32)
        if flip:
            src = src[[1, 0, 3, 2]]
        dst = quad_uv.astype(np.float32)
        m = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(
            self._marker_textures[obj.marker_id], m, (w, h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
        )

    def project_full_face_uv(self, obj: SceneObject, camera_pose: np.ndarray) -> np.ndarray:
        """Projected FULL +Z-face corners (the whole tile target), ArUco order."""
        corners_obj = np.array(
            [
                [obj.size[0] / 2.0, -obj.size[1] / 2.0, obj.size[2] / 2.0],
                [-obj.size[0] / 2.0, -obj.size[1] / 2.0, obj.size[2] / 2.0],
                [-obj.size[0] / 2.0, obj.size[1] / 2.0, obj.size[2] / 2.0],
                [obj.size[0] / 2.0, obj.size[1] / 2.0, obj.size[2] / 2.0],
            ],
            dtype=np.float64,
        )
        corners_world = (
            obj.world_pose[:3, :3] @ corners_obj.T + obj.world_pose[:3, 3:]
        ).T
        corners_cam = (
            camera_pose[:3, :3] @ corners_world.T + camera_pose[:3, 3:]
        ).T
        uvw = corners_cam @ self.intrinsics.matrix.T
        return uvw[:, :2] / uvw[:, 2:3]

    def project_face_uv(self, obj: SceneObject, camera_pose: np.ndarray) -> np.ndarray:
        """Projected +Z-face corners in ArUco order (helper for tests)."""
        corners_obj = self.marker_corners_3d(obj.marker_id)
        corners_world = (
            obj.world_pose[:3, :3] @ corners_obj.T + obj.world_pose[:3, 3:]
        ).T
        corners_cam = (
            camera_pose[:3, :3] @ corners_world.T + camera_pose[:3, 3:]
        ).T
        uvw = corners_cam @ self.intrinsics.matrix.T
        return uvw[:, :2] / uvw[:, 2:3]


def default_intrinsics(width: int = 640, height: int = 480) -> CameraIntrinsics:
    """Default synthetic camera intrinsics."""
    fx = 550.0 * max(width, height) / 640.0
    return CameraIntrinsics(width=width, height=height, fx=fx, fy=fx,
                            cx=width / 2.0, cy=height / 2.0)
