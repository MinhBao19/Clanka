import math
from time import perf_counter


class SimulationClock:
    """Tracks simulation time and real-time scheduling."""

    def __init__(
        self,
        timestep: float,
        realtime_factor: float = 1.0,
    ):

        if not math.isfinite(timestep) or timestep <= 0:
            raise ValueError(
                "Timestep must be finite and positive"
            )

        self._timestep = float(timestep)

        self._realtime_factor = 1.0
        self.realtime_factor = realtime_factor

        self._step_count = 0

        self._wall_anchor = perf_counter()
        self._simulation_anchor = 0.0

    @property
    def timestep(self) -> float:
        return self._timestep

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def simulation_time(self) -> float:
        return self._step_count * self._timestep

    @property
    def realtime_factor(self) -> float:
        return self._realtime_factor

    @realtime_factor.setter
    def realtime_factor(self, value: float) -> None:

        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                "Realtime factor must be finite and positive"
            )

        self._realtime_factor = float(value)

    def advance(self, steps: int = 1) -> None:

        if (
            isinstance(steps, bool)
            or not isinstance(steps, int)
            or steps < 1
        ):
            raise ValueError(
                "Steps must be a positive integer"
            )

        self._step_count += steps

    def synchronise(self) -> None:
        """Anchor real-time scheduling to the current state."""

        self._wall_anchor = perf_counter()

        self._simulation_anchor = (
            self.simulation_time
        )

    def reset(self) -> None:

        self._step_count = 0

        self.synchronise()

    def set_realtime_factor(self, factor: float) -> None:

        self.realtime_factor = factor

        self.synchronise()

    def target_wall_time(self) -> float:

        simulated_elapsed = (
            self.simulation_time
            - self._simulation_anchor
        )

        return (
            self._wall_anchor
            + simulated_elapsed / self.realtime_factor
        )

    def delay(self) -> float:

        return max(
            0.0,
            self.target_wall_time() - perf_counter(),
        )

    def lag(self) -> float:

        return max(
            0.0,
            perf_counter() - self.target_wall_time(),
        )
