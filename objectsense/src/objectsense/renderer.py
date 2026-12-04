"""Synthetic scene renderer: textured boxes with ArUco marker faces.

A pure-numpy software rasteriser using the pinhole model. Each box carries a
unique ArUco marker (DICT_6X6_50) on its +Z face, centred. Painter ordering:
faces are sorted by mean view-space depth and drawn back-to-front with
cv2.fillPoly. An additive Gaussian noise option is provided.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .types import CameraIntrinsics, ObjectPose

MARKER_DICT = cv2.aruco.DICT_6X6_50


@dataclass(frozen=True)
class SceneBox:
    """A textured box in the world."""

    object_id: str
    object_class: str
    size: np.ndarray  # (3,) full extents (x, y, z) metres
    pose: np.ndarray  # 4x4 world pose (box frame centred in the box)
    color: tuple  # BGR base color

    @property
    def marker_half(self) -> float:
        """Marker half-size in metres (fits inside the smallest face / 2)."""
        return float(0.5 * min(self.size.min() * 0.8, 0.08))

    def marker_corners_3d(self) -> np.ndarray:
        """Marker corner coordinates in the box frame.

        Marker lies on the +Z face, centred, with corners ordered as OpenCV
        ArUco convention: top-left, top-right, bottom-right, bottom-left in
        marker coordinates (x right, y down, viewed from +Z looking at the
        face, i.e. from outside the box).
        """
        h = self.marker_half
        # Box axes: x, y, z aligned with size. Face at +Z, z = size.z/2.
        z = float(self.size[2]) / 2.0
        return np.array(
            [
                [-h, -h, z],
                [h, -h, z],
                [h, h, z],
                [-h, h, z],
            ],
            dtype=np.float64,
        )

    def corners_3d(self) -> np.ndarray:
        """The 8 box corners in the box frame."""
        sx, sy, sz = self.size / 2.0
        c = np.array(
            [
                [sx, sy, sz], [sx, sy, -sz], [sx, -sy, sz], [sx, -sy, -sz],
                [-sx, sy, sz], [-sx, sy, -sz], [-sx, -sy, sz], [-sx, -sy, -sz],
            ]
        )
        return c


_BOX_FACES = [  # indices into the 8 corners, CCW seen from outside
    [0, 1, 3, 2],  # +X
    [4, 6, 7, 5],  # -X
    [0, 2, 6, 4],  # +Z  (front/marker face)
    [1, 5, 7, 3],  # -Z
    [0, 4, 5, 1],  # +Y
    [2, 3, 7, 6],  # -Y
]
_FACE_NORMALS = np.array(
    [[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, 1, 0], [0, -1, 0]], dtype=float
)
_FACE_SHADE = np.array([0.8, 0.55, 1.0, 0.35, 0.65, 0.45])  # diffuse-ish factors


class SyntheticScene:
    """A scene of marker-faced boxes rendered with a numpy pinhole model."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        n_objects: int = 5,
        room_size: tuple = (0.6, 0.4, 0.4),
        marker_classes: dict | None = None,
        seed: int = 0,
    ):
        self.intr = intrinsics
        rng = np.random.default_rng(seed)
        # Marker id -> class mapping (ArUco ids 0..49 in DICT_6X6_50).
        self.marker_classes = marker_classes or {0: "can", 1: "cup", 2: "box", 3: "book", 4: "bottle"}
        self.boxes: list[SceneBox] = []
        colors = [(60, 90, 190), (80, 170, 60), (190, 90, 60), (150, 60, 170), (60, 180, 180)]
        n = min(n_objects, 50)
        xs = np.linspace(-room_size[0] / 2 + 0.08, room_size[0] / 2 - 0.08, n)
        for i in range(n):
            cls = self.marker_classes.get(i, f"obj{i}")
            size = rng.uniform(0.06, 0.12, size=3)
            pose = np.eye(4)
            pose[:3, 3] = [xs[i], rng.uniform(-0.1, 0.1), 0.0]
            self.boxes.append(
                SceneBox(
                    object_id=f"{cls}_{i}",
                    object_class=cls,
                    size=size,
                    pose=pose,
                    color=colors[i % len(colors)],
                )
            )
        self._markers = {}
        adict = cv2.aruco.getPredefinedDictionary(MARKER_DICT)
        for b in self.boxes:
            mid = int(b.object_id.rsplit("_", 1)[1])
            m = cv2.aruco.generateImageMarker(adict, mid, 128)
            m = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
            self._markers[b.object_id] = m

    # ------------------------------------------------------------------ util
    def _project(self, pts_cam: np.ndarray) -> tuple:
        """Project Nx3 camera-frame points; returns (uv Nx2, depth N)."""
        z = pts_cam[:, 2]
        u = self.intr.fx * pts_cam[:, 0] / z + self.intr.cx
        v = self.intr.fy * pts_cam[:, 1] / z + self.intr.cy
        return np.stack([u, v], axis=1), z

    def _transform_to_cam(self, pts_world: np.ndarray, cam_pose: np.ndarray) -> np.ndarray:
        """world -> camera: p_cam = R_wc^T (p_w - t_wc) with cam_pose being
        the camera-to-world pose (R, t) mapping camera coords into world."""
        R = cam_pose[:3, :3]
        t = cam_pose[:3, 3]
        return (pts_world - t) @ R  # (R^T applied to rows) == R.T @ p

    # ------------------------------------------------------------------ render
    def render(
        self,
        camera_pose: np.ndarray,
        noise_std: float = 0.0,
        rng: np.random.Generator | None = None,
    ):
        """Render the scene.

        Parameters
        ----------
        camera_pose : 4x4 camera-to-world pose (T maps camera frame into
            world frame). Camera looks along its own +Z axis.
        noise_std : std of additive Gaussian pixel noise.

        Returns
        -------
        (image HxWx3 uint8 BGR, gt_poses dict object_id -> ObjectPose)
        """
        W, H = self.intr.width, self.intr.height
        img = np.zeros((H, W, 3), dtype=np.uint8)
        # Simple room backdrop gradient so the image is not pure black.
        bg = np.linspace(30, 55, H, dtype=np.uint8)
        img[:] = bg[:, None][:, :, None].repeat(W, axis=1)[..., None].squeeze()[..., None]
        img = np.ascontiguousarray(img)

        cam_R_inv = camera_pose[:3, :3].T
        cam_t = camera_pose[:3, 3]

        draw_calls = []  # (depth, poly, color)
        for b in self.boxes:
            cw = b.pose[:3, :3] @ b.corners_3d().T + b.pose[:3, 3]  # world, 3x8
            cc = cam_R_inv @ (cw - cam_t[:, None])  # camera, 3x8
            depth = cc[2].mean()
            if cc[2].min() <= 1e-4:
                continue  # behind / touching the camera plane: skip whole box
            uv, _ = self._project(cc.T)
            uv_i = np.round(uv).astype(np.int32)
            for fi, face in enumerate(_BOX_FACES):
                poly = uv_i[face]
                if (
                    poly[:, 0].max() < 0
                    or poly[:, 0].min() >= W
                    or poly[:, 1].max() < 0
                    or poly[:, 1].min() >= H
                ):
                    continue
                shade = _FACE_SHADE[fi]
                color = tuple(int(c * shade) for c in b.color)
                if fi == 2:  # +Z marker face: paste the marker texture
                    draw_calls.append((depth, poly, color, b))
                else:
                    draw_calls.append((depth, poly, color, None))

        # Painter ordering: farthest first.
        draw_calls.sort(key=lambda c: -c[0])
        for depth, poly, color, mbox in draw_calls:
            cv2.fillPoly(img, [poly], color)
            if mbox is not None:
                self._paste_marker(img, poly, mbox)

        if noise_std > 0:
            rng = rng or np.random.default_rng(0)
            img = img.astype(np.float32) + rng.normal(0, noise_std, img.shape)
            img = np.clip(img, 0, 255).astype(np.uint8)

        gt_poses = self.ground_truth(camera_pose)
        return img, gt_poses

    def _paste_marker(self, img: np.ndarray, face_poly: np.ndarray, box: SceneBox):
        """Warp the marker texture onto the face quadrilateral."""
        marker = self._markers[box.object_id]
        mh = box.marker_half
        sx, sy, sz = box.size / 2.0
        # Source quad: where the marker sits on the face, in face-plane coords.
        # Face is +Z: plane coords (x, y) at z = +sz.
        src = np.array(
            [
                [-mh, -mh],
                [mh, -mh],
                [mh, mh],
                [-mh, mh],
            ],
            dtype=np.float32,
        )
        # The four face corners correspond to (±sx, ±sy); map metrically.
        dst = face_poly.astype(np.float32)
        # Solve a similarity from metric plane to pixels using the known
        # face corner positions and marker size: build homography directly.
        # Face corners in metric plane, in _BOX_FACES[2] order:
        # [0]= ( sx, sy), [2]=( sx,-sy), [6]=(-sx,-sy), [4]=(-sx, sy)
        face_metric = np.array(
            [[sx, sy], [sx, -sy], [-sx, -sy], [-sx, sy]], dtype=np.float32
        )
        # dest quad for the full marker region (margin included) is the inner
        # square scaled by marker half size relative to face half extents.
        Hm, _ = cv2.findHomography(src * 1.0, dst, cv2.RANSAC)
        # Better: compute homography from face_metric -> face_poly pixels, then
        # transform the marker's metric corners.
        Hf, _ = cv2.findHomography(face_metric, face_poly.astype(np.float32))
        # Marker region in metric plane corners (same order as src above).
        mquad = np.array(
            [[-mh, -mh], [mh, -mh], [mh, mh], [-mh, mh]], dtype=np.float32
        )
        mpix = cv2.perspectiveTransform(mquad.reshape(-1, 1, 2), Hf).reshape(-1, 2)
        # Perspective-warp the 128px marker image into mpix.
        dst_quad = mpix.astype(np.float32)
        Hm2, _ = cv2.findHomography(
            np.array(
                [[0, 0], [127, 0], [127, 127], [0, 127]], dtype=np.float32
            ),
            dst_quad,
        )
        warped = cv2.warpPerspective(
            marker, Hm2, (img.shape[1], img.shape[0]),
            flags=cv2.INTER_LINEAR, dst=img,
            borderMode=cv2.BORDER_TRANSPARENT,
        )

    def ground_truth(self, camera_pose: np.ndarray) -> dict:
        """Ground-truth object poses in the camera frame."""
        R_inv = camera_pose[:3, :3].T
        t = camera_pose[:3, 3]
        out = {}
        for b in self.boxes:
            p_cam = R_inv @ (b.pose[:3, 3] - t)
            R_cam = R_inv @ b.pose[:3, :3]
            out[b.object_id] = ObjectPose(
                object_id=b.object_id,
                object_class=b.object_class,
                position=p_cam,
                rotation=R_cam,
                confidence=1.0,
                source="ground_truth",
            )
        return out


def default_intrinsics(width: int = 640, height: int = 480) -> CameraIntrinsics:
    """Typical webcam-like intrinsics."""
    fx = 0.8 * width
    return CameraIntrinsics(
        width=width, height=height, fx=fx, fy=fx, cx=width / 2, cy=height / 2, distortion=()
    )
