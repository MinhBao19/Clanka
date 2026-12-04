from pathlib import Path
from time import perf_counter

import mujoco

from robotsim.rendering import (
    AssetCache,
    extract_rendering_assets,
)


ROOT = Path(__file__).resolve().parents[1]


def load_model(robot_name):

    path = (
        ROOT
        / "assets"
        / "robots"
        / robot_name
        / "scene.xml"
    )

    return mujoco.MjModel.from_xml_path(
        str(path)
    )


def format_bytes(value):

    return f"{value / 1_000_000:.3f} MB"


def main():

    cache = AssetCache()

    manifests = []

    robots = [

        (
            "panda_1",
            "franka_emika_panda",
        ),

        (
            "panda_2",
            "franka_emika_panda",
        ),

        (
            "ur5e_1",
            "universal_robots_ur5e",
        ),
    ]

    print("=" * 70)

    print("RENDERING ASSET CACHE DEMONSTRATION")

    print("=" * 70)

    for instance_name, robot_name in robots:

        print(
            f"\nLoading {instance_name}..."
        )

        model = load_model(
            robot_name
        )

        before = cache.get_statistics()

        start = perf_counter()

        manifest = extract_rendering_assets(

            model,

            instance_name,

            cache,
        )

        elapsed = perf_counter() - start

        manifests.append(manifest)

        after = cache.get_statistics()

        print(
            f"Mesh references: "
            f"{len(manifest.meshes)}"
        )

        print(
            f"Texture references: "
            f"{len(manifest.textures)}"
        )

        print(
            f"Referenced assets: "
            f"{manifest.reference_count}"
        )

        print(
            f"New unique assets: "
            f"{after.asset_count - before.asset_count}"
        )

        print(
            f"Cache hits: "
            f"{after.hits - before.hits}"
        )

        print(
            f"Referenced payload: "
            f"{format_bytes(manifest.total_byte_count)}"
        )

        print(
            f"Additional cache memory: "
            f"{format_bytes(after.byte_count - before.byte_count)}"
        )

        print(
            f"Extraction time: "
            f"{elapsed * 1000:.3f} ms"
        )

    stats = cache.get_statistics()

    total_references = sum(

        manifest.reference_count

        for manifest in manifests
    )

    total_uncached_bytes = sum(

        manifest.total_byte_count

        for manifest in manifests
    )

    saved_bytes = (
        total_uncached_bytes
        - stats.byte_count
    )

    reduction = (

        100.0 * saved_bytes
        / total_uncached_bytes

        if total_uncached_bytes

        else 0.0
    )

    print("\n" + "=" * 70)

    print("FINAL CACHE STATISTICS")

    print("=" * 70)

    print(
        f"Asset references: {total_references}"
    )

    print(
        f"Unique assets:    {stats.asset_count}"
    )

    print(
        f"Unique meshes:    {stats.mesh_count}"
    )

    print(
        f"Unique textures:  {stats.texture_count}"
    )

    print(
        f"Cache hits:       {stats.hits}"
    )

    print(
        f"Cache misses:     {stats.misses}"
    )

    print(
        f"Cache hit rate:   {stats.hit_rate:.2%}"
    )

    print(
        f"\nUncached payload: "
        f"{format_bytes(total_uncached_bytes)}"
    )

    print(
        f"Cached payload:   "
        f"{format_bytes(stats.byte_count)}"
    )

    print(
        f"Memory saved:     "
        f"{format_bytes(saved_bytes)}"
    )

    print(
        f"Reduction:        {reduction:.2f}%"
    )

    first_panda = manifests[0]

    second_panda = manifests[1]

    assert tuple(

        reference.content_hash

        for reference in first_panda.references

    ) == tuple(

        reference.content_hash

        for reference in second_panda.references
    )

    assert stats.byte_count <= total_uncached_bytes

    print("\nIdentical Panda asset reuse: PASS")

    print("Asset extraction and caching: PASS")

    print("=" * 70)


if __name__ == "__main__":

    main()
