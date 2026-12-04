from pathlib import Path
from time import perf_counter

import mujoco


ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "Franka Panda": (
        ROOT / "assets/robots/franka_emika_panda/scene.xml"
    ),
    "UR5e": (
        ROOT / "assets/robots/universal_robots_ur5e/scene.xml"
    ),
}

STEPS = 100_000


def test_model(name: str, path: Path) -> None:
    print(f"\n{'=' * 60}")
    print(name)
    print(f"{'=' * 60}")

    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)

    print(f"Bodies:       {model.nbody}")
    print(f"Joints:       {model.njnt}")
    print(f"DOF:          {model.nv}")
    print(f"Actuators:    {model.nu}")
    print(f"Timestep:     {model.opt.timestep:.6f} s")

    for _ in range(1000):
        mujoco.mj_step(model, data)

    mujoco.mj_resetData(model, data)

    start = perf_counter()

    for _ in range(STEPS):
        mujoco.mj_step(model, data)

    elapsed = perf_counter() - start
    simulated_time = STEPS * model.opt.timestep

    print(f"Steps:        {STEPS:,}")
    print(f"Wall time:    {elapsed:.4f} s")
    print(f"Sim time:     {simulated_time:.4f} s")
    print(f"Throughput:   {STEPS / elapsed:,.0f} steps/s")
    print(f"Step latency: {elapsed / STEPS * 1e6:.2f} us")
    print(f"RT factor:    {simulated_time / elapsed:.2f}x")
    print("Status:       PASS")


def main() -> None:
    print(f"MuJoCo version: {mujoco.__version__}")

    for name, path in MODELS.items():
        test_model(name, path)

    print("\nAll reference models passed.")


if __name__ == "__main__":
    main()
