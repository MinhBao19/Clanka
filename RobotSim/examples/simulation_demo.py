import argparse

from pathlib import Path
from time import sleep

from robotsim.configuration import ConfigLoader

from robotsim.core import (
    SimulationEngine,
    SimulationMode,
    SimulationStatus,
)

from robotsim.diagnostics import configure_logging


ROOT = Path(__file__).resolve().parents[1]


def print_statistics(engine: SimulationEngine) -> None:

    stats = engine.get_statistics()

    print(f"Status:          {engine.status.value}")
    print(f"Mode:            {engine.mode.value}")
    print(f"Steps:           {stats.step_count:,}")
    print(f"Simulation time: {stats.simulation_time:.6f} s")
    print(f"Active time:     {stats.active_wall_time:.6f} s")
    print(f"Physics time:    {stats.physics_wall_time:.6f} s")
    print(f"Throughput:      {stats.steps_per_second:,.0f} steps/s")
    print(f"Realtime factor: {stats.realtime_factor:.2f}x")
    print(f"Physics speed:   {stats.physics_steps_per_second:,.0f} steps/s")
    print(f"Step latency:    {stats.mean_physics_step_us:.2f} us")
    print(f"Physics usage:   {stats.physics_utilisation * 100:.2f}%")


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/simulation.yaml",
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=100_000,
    )

    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("--duration must be positive")

    if args.steps < 1:
        parser.error("--steps must be positive")

    config = ConfigLoader(ROOT).load(args.config)

    configure_logging(config.logging)

    config.simulation.mode = "realtime"
    config.simulation.realtime_factor = 1.0
    config.simulation.start_paused = False
    config.simulation.max_steps = None

    with SimulationEngine(config) as engine:

        # =====================================================
        # Test 1: Real-time execution
        # =====================================================

        print("\nTEST 1: REALTIME EXECUTION")
        print("=" * 60)

        engine.start()

        sleep(args.duration)

        engine.pause()

        print_statistics(engine)

        assert engine.status == SimulationStatus.PAUSED

        # =====================================================
        # Test 2: Pause
        # =====================================================

        print("\nTEST 2: PAUSE VALIDATION")
        print("=" * 60)

        paused_steps = engine.step_count

        sleep(0.5)

        assert engine.step_count == paused_steps

        print("Simulation remained stationary: PASS")

        # =====================================================
        # Test 3: Manual stepping
        # =====================================================

        print("\nTEST 3: MANUAL STEPPING")
        print("=" * 60)

        engine.step(100)

        assert engine.step_count == paused_steps + 100

        print(f"Previous steps: {paused_steps}")
        print(f"Current steps:  {engine.step_count}")
        print("Manual stepping: PASS")

        # =====================================================
        # Test 4: Reset
        # =====================================================

        print("\nTEST 4: RESET")
        print("=" * 60)

        engine.reset()

        assert engine.step_count == 0
        assert engine.simulation_time == 0.0
        assert engine.get_state().time == 0.0

        print("Simulation reset: PASS")

        # =====================================================
        # Test 5: Scaled real-time
        # =====================================================

        print("\nTEST 5: SCALED REALTIME (2X)")
        print("=" * 60)

        engine.set_realtime_factor(2.0)

        engine.resume()

        sleep(args.duration)

        engine.pause()

        print_statistics(engine)

        # =====================================================
        # Test 6: Accelerated execution
        # =====================================================

        print("\nTEST 6: ACCELERATED EXECUTION")
        print("=" * 60)

        engine.reset()

        engine.set_mode(
            SimulationMode.ACCELERATED
        )

        engine.resume()

        sleep(args.duration)

        engine.pause()

        print_statistics(engine)

        # =====================================================
        # Test 7: Fixed-step execution
        # =====================================================

        print("\nTEST 7: FIXED-STEP EXECUTION")
        print("=" * 60)

        engine.reset()

        engine.set_mode(
            SimulationMode.FIXED_STEP
        )

        engine.step(args.steps)

        print_statistics(engine)

        assert engine.step_count == args.steps

        # =====================================================
        # Test 8: Stop
        # =====================================================

        print("\nTEST 8: STOP")
        print("=" * 60)

        engine.stop()

        assert engine.status == SimulationStatus.STOPPED

        print("Simulation stopped: PASS")

    print("\nALL SIMULATION DEMONSTRATIONS PASSED")


if __name__ == "__main__":
    main()
