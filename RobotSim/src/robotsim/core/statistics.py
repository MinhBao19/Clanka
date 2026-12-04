from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SimulationStatistics:

    step_count: int

    simulation_time: float

    active_wall_time: float

    physics_wall_time: float

    steps_per_second: float

    realtime_factor: float

    physics_steps_per_second: float

    mean_physics_step_us: float

    physics_utilisation: float
