import argparse

from pathlib import Path

from statistics import median

from time import perf_counter

from robotsim.configuration import ConfigLoader

from robotsim.core import SimulationEngine


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--config",

        default="configs/multi_robot.yaml",
    )

    parser.add_argument(

        "--samples",

        type=int,

        default=1000,
    )

    args = parser.parse_args()

    if args.samples <= 0:

        parser.error(
            "--samples must be positive"
        )

    config = ConfigLoader(ROOT).load(
        ROOT / args.config
    )

    config.simulation.mode = "fixed_step"

    print("=" * 70)

    print("RENDERING INTEGRATION DEMONSTRATION")

    print("=" * 70)

    start = perf_counter()

    with SimulationEngine(config) as engine:

        startup_time = (
            perf_counter() - start
        )

        print(
            f"\nEngine startup: "
            f"{startup_time * 1000:.3f} ms"
        )

        print(
            f"Scene: {engine.scene.name}"
        )

        print(
            f"Robots: {engine.robot_names}"
        )

        print("\nInitialising rendering...")

        start = perf_counter()

        metadata = engine.get_rendering_metadata()

        manifest = engine.get_asset_manifest()

        extraction_time = (
            perf_counter() - start
        )

        print(
            f"Scene revision: "
            f"{engine.get_scene_revision()}"
        )

        print(
            f"Geometries: "
            f"{metadata.geometry_count}"
        )

        print(
            f"Mesh references: "
            f"{metadata.mesh_count}"
        )

        print(
            f"Texture references: "
            f"{metadata.texture_count}"
        )

        print(
            f"Unique assets: "
            f"{manifest.unique_asset_count}"
        )

        print(
            f"Referenced payload: "
            f"{manifest.total_byte_count / 1e6:.3f} MB"
        )

        print(
            f"Cached payload: "
            f"{manifest.unique_byte_count / 1e6:.3f} MB"
        )

        print(
            f"Rendering initialisation: "
            f"{extraction_time * 1000:.3f} ms"
        )

        snapshot = engine.get_rendering_snapshot()

        print("\nSnapshot information:")

        print(
            f"Bodies: "
            f"{snapshot.body_count}"
        )

        print(
            f"Payload: "
            f"{snapshot.byte_count} bytes"
        )

        print(
            f"Bandwidth at 60 FPS: "
            f"{snapshot.byte_count * 60 / 1000:.3f} kB/s"
        )

        print("\nBenchmarking snapshot generation...")

        # Warm-up
        for _ in range(100):

            engine.get_rendering_snapshot()

        durations = []

        for _ in range(args.samples):

            start = perf_counter()

            snapshot = (
                engine.get_rendering_snapshot()
            )

            snapshot.packed_transforms()

            durations.append(

                perf_counter() - start
            )

        median_duration = median(durations)

        ordered = sorted(durations)

        p95 = ordered[
            int(0.95 * (len(ordered) - 1))
        ]

        print(
            f"Samples: "
            f"{args.samples}"
        )

        print(
            f"Median generation time: "
            f"{median_duration * 1e6:.3f} us"
        )

        print(
            f"P95 generation time: "
            f"{p95 * 1e6:.3f} us"
        )

        print(
            f"Snapshot throughput: "
            f"{1.0 / median_duration:,.0f} snapshots/s"
        )

        print(
            f"Estimated generation time at 60 FPS: "
            f"{median_duration * 60 * 1000:.3f} ms/s"
        )

        print("\nTesting simulation updates...")

        engine.step(1000)

        snapshot = engine.get_rendering_snapshot()

        print(
            f"Simulation time: "
            f"{snapshot.simulation_time:.3f} s"
        )

        print(
            f"Simulation steps: "
            f"{snapshot.step_count}"
        )

        assert snapshot.step_count == 1000

        revision = snapshot.scene_revision

        engine.reset()

        restored = engine.get_rendering_snapshot()

        assert restored.simulation_time == 0.0

        assert restored.step_count == 0

        assert restored.scene_revision == revision

        print("\nRendering integration: PASS")

        print("Simulation reset: PASS")

        print("Scene revision preservation: PASS")

    print("=" * 70)


if __name__ == "__main__":

    main()
