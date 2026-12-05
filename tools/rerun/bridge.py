import argparse
from contextlib import nullcontext
from pathlib import Path
import subprocess

import numpy as np
import requests
import rerun as rr
import rerun.blueprint as rrb
import trimesh

from streaming import stream
from tools.digital_twin.perception_overlay import DEFAULT_SCENE_URL, PerceptionPoller


def send_blueprint(args, robot_names):
    def plot(name, group, field, limit):
        return rrb.TimeSeriesView(
            name=name, origin="/telemetry",
            contents=[f"/telemetry/{robot}/{group}/{field}" for robot in robot_names],
            axis_y=rrb.ScalarAxis(range=[-limit, limit], zoom_lock=True),
            time_ranges=[rrb.VisibleTimeRange(
                timeline, start=rrb.TimeRangeBoundary.cursor_relative(seconds=-args.window_secs),
                end=rrb.TimeRangeBoundary.cursor_relative(),
            ) for timeline in ("log_time", "sim_time")],
        )
    rr.send_blueprint(rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                name="RobotSim", origin="/world",
                background=rrb.Background(kind=rrb.components.BackgroundKind.GradientDark),
            ),
            rrb.Vertical(
                plot("Joint positions (rad or m)", "joints", "position", args.position_range),
                plot("Joint velocities (rad/s or m/s)", "joints", "velocity", args.velocity_range),
                plot("Actuator forces (N or Nm)", "actuators", "force", args.force_range),
                plot("Actuator controls", "actuators", "control", args.control_range),
            ), column_shares=[3, 2],
        ), rrb.TimePanel(timeline="log_time"), auto_layout=False, auto_views=False,
    ), make_active=True)


def vertex_normals(mesh):
    """Area-weighted normals without trimesh's optional SciPy dependency."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    triangles = vertices[faces]
    normals = np.zeros_like(vertices)
    face_normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.divide(normals, lengths, out=normals, where=lengths > 0)


class RobotSimAPI:
    def __init__(self, base_url):
        self.base_url = base_url.rstrip("/") + "/api/v1"
        self.session = requests.Session()
        self.mesh_cache = {}
        self.body_ids = set()
        self.session.trust_env = False

    def get(self, path):
        response = self.session.get(
            self.base_url + path, timeout=15
        )
        response.raise_for_status()
        return response.json()

    def array(self, content_hash, name, description):
        response = self.session.get(
            f"{self.base_url}/rendering/assets/"
            f"{content_hash}/{name}",
            timeout=30,
        )
        response.raise_for_status()

        return np.frombuffer(
            response.content,
            dtype=np.dtype(description["dtype"]),
        ).reshape(description["shape"]).copy()

    def mesh(self, content_hash):
        if content_hash not in self.mesh_cache:
            description = self.get(
                f"/rendering/assets/{content_hash}"
            )
            arrays = description["arrays"]

            vertices = self.array(
                content_hash, "vertices", arrays["vertices"]
            )
            faces = self.array(
                content_hash, "faces", arrays["faces"]
            )

            self.mesh_cache[content_hash] = trimesh.Trimesh(
                vertices=vertices,
                faces=faces,
                process=False,
            )

        return self.mesh_cache[content_hash]


def primitive(info):
    """Convert RobotSim primitive dimensions into triangle meshes."""
    x, y, z = info["size"]
    kind = info["type"]

    if kind == "box":
        return trimesh.creation.box(
            extents=[2 * x, 2 * y, 2 * z]
        )

    if kind == "sphere":
        return trimesh.creation.icosphere(
            subdivisions=2, radius=x
        )

    if kind == "ellipsoid":
        mesh = trimesh.creation.icosphere(
            subdivisions=2, radius=1
        )
        mesh.apply_scale([x, y, z])
        return mesh

    if kind == "cylinder":
        return trimesh.creation.cylinder(
            radius=x, height=2 * y, sections=32
        )

    if kind == "capsule":
        mesh = trimesh.creation.capsule(
            radius=x, height=2 * y
        )
        # Keep the capsule centered at its geometry origin.
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
        return mesh

    if kind == "plane":
        # Display an infinite plane as a finite surface.
        half_x = x if x > 0 else 10
        half_y = y if y > 0 else 10

        return trimesh.Trimesh(
            vertices=[
                [-half_x, -half_y, 0],
                [half_x, -half_y, 0],
                [half_x, half_y, 0],
                [-half_x, half_y, 0],
            ],
            faces=[[0, 1, 2], [0, 2, 3]],
            process=False,
        )

    return None


def log_scene(api, include_collision):
    metadata = api.get("/rendering/metadata")
    manifest = api.get("/rendering/manifest")

    if metadata["scene_revision"] != manifest["scene_revision"]:
        raise RuntimeError(
            "Scene changed during loading. Restart the bridge."
        )

    mesh_hashes = {
        item["source_id"]: item["content_hash"]
        for item in manifest["meshes"]
    }

    visual_bodies = {
        item["body_id"]
        for item in metadata["geometries"]
        if item["group"] == 2
    }

    rr.log(
        "world",
        rr.ViewCoordinates.RIGHT_HAND_Z_UP,
        static=True,
    )

    loaded = 0

    for info in metadata["geometries"]:
        collision = (
            info["group"] == 3
            or (
                info["group"] == 0
                and info["body_id"] in visual_bodies
                and (
                    info["collision_type"] != 0
                    or info["collision_affinity"] != 0
                )
            )
        )

        if collision and not include_collision:
            continue

        if info["type"] == "mesh":
            mesh = api.mesh(mesh_hashes[info["mesh_id"]])
        else:
            mesh = primitive(info)

        if mesh is None:
            print(
                f"Skipping unsupported geometry: "
                f"{info['name']} ({info['type']})"
            )
            continue

        path = (
            f"world/bodies/{info['body_id']}"
            f"/geometry/{info['id']}"
        )

        # Geometry is positioned relative to its owning body.
        rr.log(
            path,
            rr.Transform3D(
                translation=info["position"],
                rotation=rr.Quaternion(
                    xyzw=info["orientation"]
                ),
            ),
            static=True,
        )

        material = metadata.get(
            "resolved_materials", {}
        ).get(str(info["id"]), {})

        rgba = material.get("rgba", info["rgba"])
        color = (
            np.clip(np.asarray(rgba), 0, 1) * 255
        ).astype(np.uint8)

        rr.log(
            path,
            rr.Mesh3D(
                vertex_positions=np.asarray(
                    mesh.vertices, dtype=np.float32
                ),
                triangle_indices=np.asarray(
                    mesh.faces, dtype=np.uint32
                ),
                vertex_normals=np.asarray(
                    vertex_normals(mesh), dtype=np.float32
                ),
                albedo_factor=color,
            ),
            static=True,
        )
        api.body_ids.add(info["body_id"])
        loaded += 1

    print(f"Loaded {loaded} geometries.")
    return metadata["scene_revision"]


def run(args):
    args.url = args.url.rstrip("/")
    api = RobotSimAPI(args.url)
    api.get("/health")
    rr.init("clanka")
    if not args.connect and not args.save:
        try:
            args.connect = subprocess.check_output(
                [Path(__file__).with_name("view.sh").resolve(), "--ensure"], text=True, timeout=45
            ).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"Failed to start or reuse the managed Rerun viewer: {exc}") from exc
    if args.connect and args.save:
        rr.set_sinks(rr.GrpcSink(args.connect), rr.FileSink(args.save))
    elif args.connect:
        rr.connect_grpc(args.connect)
    else:
        rr.save(args.save)
    revision = log_scene(api, args.collision)
    robot_names = [robot["name"] for robot in api.get("/robots")]
    initial_states = {name: api.get(f"/robots/{name}/state")["state"] for name in robot_names}
    send_blueprint(args, robot_names)
    print(f"Bridge running with bounded {args.log_api} batches. Select log_time and Follow live.", flush=True)
    try:
        perception = PerceptionPoller(args.perception_url) if args.perception_url else nullcontext()
        with perception as poller:
            stream(args, api.body_ids, initial_states, revision, perception=poller)
    finally:
        api.session.close()
        recording = rr.get_global_data_recording()
        if recording is not None:
            recording.flush(timeout_sec=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--url", default="http://localhost:8001"
    )
    parser.add_argument("--rate", type=float, default=30, help="3D sampling rate (Hz)")
    parser.add_argument("--telemetry-rate", type=float, default=10)
    parser.add_argument("--connect", help="Existing viewer proxy URL, e.g. rerun+http://127.0.0.1:9877/proxy")
    parser.add_argument("--perception-url", nargs="?", const=DEFAULT_SCENE_URL,
                        help="Overlay live measurements when the simulator world is Baxter's base")
    parser.add_argument("--log-api", choices=("rows", "columns"), default="rows",
                        help="Grouped live rows (default), or explicit send_columns batches")
    parser.add_argument("--batch-ms", type=float, default=8, help="Maximum accumulation window (milliseconds)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-sample-age", type=float, default=0.25)
    parser.add_argument("--window-secs", type=float, default=10, help="Visible plot history; older data remains recorded")
    parser.add_argument("--stats-every", type=float, default=5)
    parser.add_argument("--duration", type=float, default=0, help="Stop after this many seconds; 0 runs indefinitely")
    parser.add_argument("--position-range", type=float, default=3.2,
                        help="Position plot +/- range; raw data is unchanged")
    parser.add_argument("--velocity-range", type=float, default=1.0)
    parser.add_argument("--force-range", type=float, default=100.0)
    parser.add_argument("--control-range", type=float, default=3.2)
    parser.add_argument(
        "--save", help="Record to an .rrd file instead of live viewing"
    )
    parser.add_argument(
        "--collision",
        action="store_true",
        help="Include collision geometry",
    )
    args = parser.parse_args()

    for name in ("rate", "telemetry_rate", "batch_ms", "max_sample_age", "window_secs", "stats_every", "position_range", "velocity_range", "force_range", "control_range"):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")

    if not 1 <= args.batch_size <= 32:
        parser.error("--batch-size must be between 1 and 32")
    if not np.isfinite(args.duration) or args.duration < 0:
        parser.error("--duration must be finite and nonnegative")
    if args.batch_ms / 1000 > args.max_sample_age:
        parser.error("--batch-ms must not exceed --max-sample-age")
    try:
        run(args)
    except KeyboardInterrupt:
        print("\nBridge stopped.")
    except (requests.RequestException, RuntimeError) as error:
        raise SystemExit(f"Bridge stopped: {error}")
