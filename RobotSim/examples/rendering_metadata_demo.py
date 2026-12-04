import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import mujoco

from robotsim.rendering import (
    extract_rendering_metadata,
)


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--robot",

        choices=[
            "franka_emika_panda",
            "universal_robots_ur5e",
        ],

        default="franka_emika_panda",
    )

    args = parser.parse_args()

    model_path = (
        ROOT
        / "assets"
        / "robots"
        / args.robot
        / "scene.xml"
    )

    model = mujoco.MjModel.from_xml_path(
        str(model_path)
    )

    start = perf_counter()

    metadata = extract_rendering_metadata(
        model,
        args.robot,
    )

    elapsed = perf_counter() - start

    print("=" * 70)
    print("RENDERING METADATA DEMONSTRATION")
    print("=" * 70)

    print(
        f"\nModel: {metadata.model_name}"
    )

    print("\nModel inventory:")

    print(
        f"Bodies:     {model.nbody}"
    )

    print(
        f"Geometries: {metadata.geometry_count}"
    )

    print(
        f"Meshes:     {metadata.mesh_count}"
    )

    print(
        f"Materials:  {metadata.material_count}"
    )

    print(
        f"Textures:   {metadata.texture_count}"
    )

    print("\nGeometry types:")

    type_counts = Counter(

        geometry.type.value

        for geometry in metadata.geometries
    )

    for name, count in sorted(
        type_counts.items()
    ):

        print(
            f"{name:20s} {count:5d}"
        )

    print("\nGeometry groups:")

    for group in metadata.geometry_groups:

        geometries = metadata.get_group_geometries(
            group
        )

        collision_count = sum(

            geometry.is_collision_enabled

            for geometry in geometries
        )

        print(

            f"Group {group}: "

            f"{len(geometries)} geometries | "

            f"{collision_count} collision-enabled"
        )

    print("\nMesh inventory:")

    total_vertices = sum(

        mesh.vertex_count

        for mesh in metadata.meshes
    )

    total_faces = sum(

        mesh.face_count

        for mesh in metadata.meshes
    )

    print(
        f"Total vertices: {total_vertices:,}"
    )

    print(
        f"Total faces:    {total_faces:,}"
    )

    print("\nMaterial inventory:")

    for material in metadata.materials:

        print(

            f"{material.name:20s} "

            f"RGBA={material.rgba} | "

            f"Metallic={material.metallic:.3f} | "

            f"Roughness={material.roughness:.3f}"
        )

    print("\nTexture inventory:")

    for texture in metadata.textures:

        print(

            f"{texture.name:20s} "

            f"{texture.width}x{texture.height} | "

            f"Channels={texture.channels} | "

            f"Bytes={texture.byte_count:,}"
        )

    print("\nTransformation streaming:")

    bytes_per_transform = 7 * 4

    geometry_bytes = (
        metadata.geometry_count
        * bytes_per_transform
    )

    body_bytes = (
        model.nbody
        * bytes_per_transform
    )

    print(
        f"Geometry payload: {geometry_bytes:,} B/frame"
    )

    print(
        f"Body payload:     {body_bytes:,} B/frame"
    )

    print(

        f"Geometry stream:  "

        f"{geometry_bytes * 60 / 1000:.2f} kB/s"
    )

    print(

        f"Body stream:      "

        f"{body_bytes * 60 / 1000:.2f} kB/s"
    )

    print(

        f"\nMetadata extraction: "

        f"{elapsed * 1000:.3f} ms"
    )

    print("\n" + "=" * 70)

    print("RENDERING METADATA DEMONSTRATION COMPLETE")

    print("=" * 70)


if __name__ == "__main__":

    main()
