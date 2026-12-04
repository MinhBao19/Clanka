import argparse
import time

import numpy as np
import requests
import rerun as rr
import rerun.blueprint as rrb
import trimesh


def send_blueprint(args, api):
    """Keep near-zero solver noise from setting the scale of every plot."""
    paths = {field: [] for field in ("position", "velocity", "force", "control")}
    for robot in api.get("/robots"):
        name = robot["name"]
        state = api.get(f"/robots/{name}/state")["state"]
        for group, fields in (("joints", ("position", "velocity")),
                              ("actuators", ("force", "control"))):
            for entity in state[group]:
                for field in fields:
                    paths[field].append(f"/telemetry/{name}/{group}/{entity}/{field}")

    def plot(name, contents, limit):
        return rrb.TimeSeriesView(
            name=name,
            origin="/telemetry",
            contents=contents,
            axis_y=rrb.ScalarAxis(range=[-limit, limit], zoom_lock=True),
        )

    rr.send_blueprint(
        rrb.Blueprint(
            rrb.Horizontal(
                rrb.Spatial3DView(name="RobotSim", origin="/world"),
                rrb.Vertical(
                    plot("Joint positions (rad or m)",
                         paths["position"], args.position_range),
                    plot("Joint velocities (rad/s or m/s)",
                         paths["velocity"], args.velocity_range),
                    plot("Actuator forces (N or Nm)",
                         paths["force"], args.force_range),
                    plot("Actuator controls (model units)",
                         paths["control"], args.control_range),
                ),
                column_shares=[3, 2],
            ),
            auto_layout=False,
            auto_views=False,
        ),
        make_active=True,
    )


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
        loaded += 1

    print(f"Loaded {loaded} geometries.")
    return metadata["scene_revision"]


def log_robot_state(name, state):
    rr.set_time("sim_time", duration=state["time"])
    root = f"telemetry/{name}"

    for joint_name, joint in state["joints"].items():
        path = f"{root}/joints/{joint_name}"

        rr.log(
            f"{path}/position",
            rr.Scalars(joint["position"]),
        )
        rr.log(
            f"{path}/velocity",
            rr.Scalars(joint["velocity"]),
        )

    for actuator_name, actuator in state["actuators"].items():
        path = f"{root}/actuators/{actuator_name}"

        rr.log(
            f"{path}/control",
            rr.Scalars(actuator["control"]),
        )
        rr.log(
            f"{path}/force",
            rr.Scalars(actuator["force"]),
        )

    rr.log(
        f"{root}/contact_count",
        rr.Scalars(state["contact_count"]),
    )


def run(args):
    api = RobotSimAPI(args.url)
    api.get("/health")

    rr.init("robotsim_bridge")

    if args.save:
        rr.save(args.save)
        print(f"Recording to {args.save}")
    else:
        rr.spawn()
        print("Streaming to Rerun Viewer.")

    send_blueprint(args, api)

    revision = log_scene(api, args.collision)
    robots = api.get("/robots")
    previous_time = None

    print("Bridge running. Press Ctrl+C to stop.")

    while True:
        started = time.monotonic()
        snapshot = api.get("/rendering/snapshot")
        sim_time = snapshot["simulation_time"]

        if snapshot["scene_revision"] != revision:
            raise RuntimeError(
                "Scene changed. Restart the bridge."
            )

        if previous_time is not None and sim_time < previous_time:
            raise RuntimeError(
                "Simulation time reset. Restart the bridge "
                "to begin a fresh recording."
            )

        previous_time = sim_time
        rr.set_time("sim_time", duration=sim_time)

        # Snapshot body poses are world-relative.
        for body_id, (position, orientation) in enumerate(
            zip(
                snapshot["body_positions"],
                snapshot["body_orientations"],
            )
        ):
            rr.log(
                f"world/bodies/{body_id}",
                rr.Transform3D(
                    translation=position,
                    rotation=rr.Quaternion(xyzw=orientation),
                ),
            )

        for robot in robots:
            name = robot["name"]
            response = api.get(f"/robots/{name}/state")
            log_robot_state(name, response["state"])

        elapsed = time.monotonic() - started
        time.sleep(max(0, 1 / args.rate - elapsed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--url", default="http://localhost:8001"
    )
    parser.add_argument("--rate", type=float, default=20)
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

    for name in ("rate", "position_range", "velocity_range", "force_range", "control_range"):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")

    try:
        run(args)
    except KeyboardInterrupt:
        print("\nBridge stopped.")
    except (requests.RequestException, RuntimeError) as error:
        raise SystemExit(f"Bridge stopped: {error}")
