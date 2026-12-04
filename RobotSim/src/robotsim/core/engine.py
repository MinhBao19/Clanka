from collections.abc import Callable, Sequence
from threading import Condition, RLock, Thread
from time import perf_counter, sleep

from robotsim.configuration.schema import RobotSimConfig

from robotsim.core.clock import SimulationClock

from robotsim.core.lifecycle import (
    LifecycleError,
    SimulationError,
    SimulationMode,
    SimulationStatus,
)

from robotsim.core.statistics import SimulationStatistics

from robotsim.diagnostics import get_logger

from robotsim.physics import (
    ModelInfo,
    PhysicsState,
    create_physics_backend,
)

from robotsim.robots import Robot

from robotsim.physics import ModelMetadata

from robotsim.scenes import Scene

from robotsim.entities import EntityType

from robotsim.rendering import (
    AssetManifest,
    AssetCacheStatistics,
    RenderingMetadata,
    RenderingSnapshot,
    VisualAsset,
    create_rendering_snapshot,
)

from robotsim.kinematics.backend import (
    KinematicsContext,
)

logger = get_logger(__name__)


class SimulationEngine:
    """Thread-safe simulation execution and lifecycle manager."""

    ACCELERATED_BATCH_SIZE = 64
    ACCELERATED_YIELD_INTERVAL = 0.005

    def __init__(self, config: RobotSimConfig):

        self.config = config

        self._lock = RLock()
        self._condition = Condition(self._lock)

        self._physics = create_physics_backend(config)

        self._clock = SimulationClock(
            timestep=self._physics.timestep,
            realtime_factor=config.simulation.realtime_factor,
        )

        self._mode = SimulationMode(
            config.simulation.mode
        )

        self._status = SimulationStatus.READY

        self._max_steps = config.simulation.max_steps

        self._thread: Thread | None = None

        self._shutdown = False

        self._error: Exception | None = None

        self._active_wall_time = 0.0
        self._physics_wall_time = 0.0

        self._active_since: float | None = None
        
        self._scene = self._physics.get_scene()

        self._robots: dict[str, Robot] = {}

        if config.scene is None:

            # Preserve the original single-robot interface,
            # including its existing model metadata.

            self._robot = Robot(self)

            self._robots[
                self._robot.name
            ] = self._robot

        else:

            for entity in self._scene.robots:

                self._robots[entity.name] = Robot(
                    self,
                    entity=entity,
                )

            self._robot = (
                next(iter(self._robots.values()))
                if len(self._robots) == 1
                else None
            )

        logger.info(
            "Simulation engine initialised | mode=%s | timestep=%.6f",
            self._mode.value,
            self._clock.timestep,
        )

    # =========================================================
    # Properties
    # =========================================================

    @property
    def status(self) -> SimulationStatus:

        with self._lock:
            return self._status

    @property
    def mode(self) -> SimulationMode:

        with self._lock:
            return self._mode

    @property
    def simulation_time(self) -> float:

        with self._lock:
            return self._clock.simulation_time

    @property
    def step_count(self) -> int:

        with self._lock:
            return self._clock.step_count

    @property
    def timestep(self) -> float:

        return self._clock.timestep

    @property
    def error(self) -> Exception | None:

        with self._lock:
            return self._error

    @property
    def robot(self) -> Robot:

        with self._lock:

            self._ensure_open()

            if self._robot is None:

                raise LifecycleError(
                    "The scene does not contain exactly one "
                    "robot. Use get_robot(name) instead."
                )

            return self._robot

    @property
    def scene(self) -> Scene:

        with self._lock:

            self._ensure_open()

            return self._scene

    @property
    def robot_names(self) -> tuple[str, ...]:

        with self._lock:

            self._ensure_open()

            return tuple(self._robots)

    @property
    def robots(self) -> tuple[Robot, ...]:

        with self._lock:

            self._ensure_open()

            return tuple(
                self._robots.values()
            )

    def get_robot(self, name: str) -> Robot:

        with self._lock:

            self._ensure_open()

            self._scene.get_robot_entity(name)

            return self._robots[name]

    def get_entity_pose(self, name: str):

        with self._lock:

            self._ensure_open()

            entity = self._scene.get_entity(name)

            if entity.root_body_name is None:

                raise LifecycleError(
                    f"Entity '{name}' has no unique root body"
                )

            metadata = self._physics.get_model_metadata()

            body = metadata.get_body(
                entity.root_body_name
            )

            state = self._physics.get_state()

            return {
                "position": tuple(
                    float(value)
                    for value in state.body_positions[
                        body.id
                    ]
                ),
                "orientation": tuple(
                    float(value)
                    for value in state.body_orientations[
                        body.id
                    ]
                ),
            }
    # =========================================================
    # Internal lifecycle helpers
    # =========================================================

    def _ensure_open(self) -> None:

        if self._status == SimulationStatus.CLOSED:
            raise LifecycleError(
                "Simulation engine is closed"
            )

    def _ensure_healthy(self) -> None:

        self._ensure_open()

        if self._status == SimulationStatus.FAILED:
            raise SimulationError(
                "Simulation failed; reset before restarting"
            ) from self._error

    def _begin_active_period(self) -> None:

        if self._active_since is None:
            self._active_since = perf_counter()

    def _end_active_period(self) -> None:

        if self._active_since is not None:

            self._active_wall_time += (
                perf_counter() - self._active_since
            )

            self._active_since = None

    def _transition(
        self,
        status: SimulationStatus,
    ) -> None:

        previous = self._status

        if previous == status:
            return

        if previous == SimulationStatus.RUNNING:
            self._end_active_period()

        self._status = status

        if status == SimulationStatus.RUNNING:
            self._begin_active_period()

        logger.debug(
            "Lifecycle transition: %s -> %s",
            previous.value,
            status.value,
        )

        self._condition.notify_all()

    def _ensure_worker(self) -> None:

        if (
            self._thread is not None
            and self._thread.is_alive()
        ):
            return

        self._thread = Thread(
            target=self._worker,
            name="robotsim-physics",
            daemon=True,
        )

        self._thread.start()

    def _remaining_steps(self) -> int | None:

        if self._max_steps is None:
            return None

        return max(
            0,
            self._max_steps - self._clock.step_count,
        )

    # =========================================================
    # Lifecycle operations
    # =========================================================

    def start(self) -> None:

        with self._condition:

            self._ensure_healthy()

            if self._status in (
                SimulationStatus.RUNNING,
                SimulationStatus.PAUSED,
            ):
                return

            if self._remaining_steps() == 0:
                raise LifecycleError(
                    "Step limit reached; reset before restarting"
                )

            self._ensure_worker()

            self._clock.synchronise()

            if (
                self._mode == SimulationMode.FIXED_STEP
                or self.config.simulation.start_paused
            ):
                self._transition(
                    SimulationStatus.PAUSED
                )
            else:
                self._transition(
                    SimulationStatus.RUNNING
                )

            logger.info(
                "Simulation started | mode=%s",
                self._mode.value,
            )

    def pause(self) -> None:

        with self._condition:

            self._ensure_healthy()

            if self._status == SimulationStatus.PAUSED:
                return

            if self._status != SimulationStatus.RUNNING:
                raise LifecycleError(
                    "Only a running simulation can be paused"
                )

            self._transition(
                SimulationStatus.PAUSED
            )

            logger.info("Simulation paused")

    def resume(self) -> None:

        with self._condition:

            self._ensure_healthy()

            if self._mode == SimulationMode.FIXED_STEP:
                raise LifecycleError(
                    "Fixed-step mode requires explicit step() calls"
                )

            if self._status == SimulationStatus.RUNNING:
                return

            if self._status != SimulationStatus.PAUSED:
                raise LifecycleError(
                    "Only a paused simulation can be resumed"
                )

            if self._remaining_steps() == 0:
                raise LifecycleError(
                    "Step limit reached; reset required"
                )

            self._clock.synchronise()

            self._transition(
                SimulationStatus.RUNNING
            )

            logger.info("Simulation resumed")

    def stop(self) -> None:

        with self._condition:

            self._ensure_open()

            if self._status == SimulationStatus.FAILED:
                return

            self._transition(
                SimulationStatus.STOPPED
            )

            logger.info("Simulation stopped")

    def reset(self) -> None:

        with self._condition:

            self._ensure_open()

            was_running = (
                self._status == SimulationStatus.RUNNING
            )

            self._end_active_period()

            try:
                self._physics.reset()

            except Exception as exc:

                self._error = exc

                self._transition(
                    SimulationStatus.FAILED
                )

                raise SimulationError(
                    "Physics reset failed"
                ) from exc

            self._clock.reset()

            self._active_wall_time = 0.0
            self._physics_wall_time = 0.0

            self._error = None

            if was_running:
                self._begin_active_period()

            elif self._status == SimulationStatus.FAILED:
                self._transition(
                    SimulationStatus.PAUSED
                )

            self._condition.notify_all()

            logger.info("Simulation reset")

    # =========================================================
    # Execution configuration
    # =========================================================

    def set_mode(
        self,
        mode: str | SimulationMode,
    ) -> None:

        mode = SimulationMode(mode)

        with self._condition:

            self._ensure_healthy()

            self._mode = mode

            self._clock.synchronise()

            if (
                mode == SimulationMode.FIXED_STEP
                and self._status == SimulationStatus.RUNNING
            ):
                self._transition(
                    SimulationStatus.PAUSED
                )

            self._condition.notify_all()

            logger.info(
                "Simulation mode changed to %s",
                mode.value,
            )

    def set_realtime_factor(
        self,
        factor: float,
    ) -> None:

        with self._condition:

            self._ensure_healthy()

            self._clock.set_realtime_factor(factor)

            self._condition.notify_all()

            logger.info(
                "Realtime factor set to %.3fx",
                factor,
            )

    # =========================================================
    # Physics execution
    # =========================================================

    def _execute_steps(self, steps: int) -> None:

        start = perf_counter()

        self._physics.step(steps)

        elapsed = perf_counter() - start

        self._physics_wall_time += elapsed

        self._clock.advance(steps)

        if self._remaining_steps() == 0:

            self._transition(
                SimulationStatus.STOPPED
            )

            logger.info(
                "Simulation reached configured step limit"
            )

    def step(self, steps: int = 1) -> None:
        """Advance the simulation manually."""

        if (
            isinstance(steps, bool)
            or not isinstance(steps, int)
            or steps < 1
        ):
            raise ValueError(
                "Steps must be a positive integer"
            )

        with self._condition:

            self._ensure_healthy()

            if self._status == SimulationStatus.RUNNING:
                raise LifecycleError(
                    "Pause the simulation before manual stepping"
                )

            remaining = self._remaining_steps()

            if remaining is not None and steps > remaining:
                raise LifecycleError(
                    "Requested steps exceed configured step limit"
                )

            start = perf_counter()

            try:

                self._execute_steps(steps)

            except Exception as exc:

                self._error = exc

                self._transition(
                    SimulationStatus.FAILED
                )

                raise SimulationError(
                    "Manual physics step failed"
                ) from exc

            finally:

                self._active_wall_time += (
                    perf_counter() - start
                )

            self._clock.synchronise()

    def _worker(self) -> None:

        logger.debug("Physics worker started")

        last_yield = perf_counter()

        while True:

            should_yield = False

            with self._condition:

                self._condition.wait_for(
                    lambda: (
                        self._shutdown
                        or self._status
                        == SimulationStatus.RUNNING
                    )
                )

                if self._shutdown:
                    break

                try:

                    if self._mode == SimulationMode.REALTIME:

                        delay = self._clock.delay()

                        if delay > 0:

                            self._condition.wait(
                                timeout=delay
                            )

                            continue

                        steps = 1

                    elif self._mode == SimulationMode.ACCELERATED:

                        steps = self.ACCELERATED_BATCH_SIZE

                    else:

                        self._transition(
                            SimulationStatus.PAUSED
                        )

                        continue

                    remaining = self._remaining_steps()

                    if remaining is not None:

                        if remaining == 0:

                            self._transition(
                                SimulationStatus.STOPPED
                            )

                            continue

                        steps = min(
                            steps,
                            remaining,
                        )

                    self._execute_steps(steps)

                    if self._mode == SimulationMode.ACCELERATED:

                        elapsed = perf_counter() - last_yield

                        if elapsed >= self.ACCELERATED_YIELD_INTERVAL:

                            should_yield = True

                except Exception as exc:

                    self._error = exc

                    self._transition(
                        SimulationStatus.FAILED
                    )

                    logger.exception(
                        "Physics execution failed"
                    )

            # Yield outside the physics lock to allow external
            # applications to acquire it.

            if should_yield:

                sleep(0.0001)

                last_yield = perf_counter()

        logger.debug("Physics worker terminated")

    # =========================================================
    # State and control
    # =========================================================

    def get_state(self) -> PhysicsState:

        with self._lock:

            self._ensure_open()

            return self._physics.get_state()

    def get_model_info(self) -> ModelInfo:

        with self._lock:

            self._ensure_open()

            return self._physics.get_model_info()

    def create_kinematics_context(
        self,
        robot_name: str,
    ) -> KinematicsContext:
        """
        Capture a consistent robot configuration.

        The returned context performs calculations
        independently of the simulation lock.
        """

        with self._lock:

            self._ensure_healthy()

            robot = self.get_robot(
                robot_name
            )

            return (
                self._physics.create_kinematics_context(
                    robot.metadata
                )
            )

    def get_model_metadata(self) -> ModelMetadata:

        with self._lock:

            self._ensure_open()

            return self._physics.get_model_metadata()



    def get_rendering_metadata(
        self,
    ) -> RenderingMetadata:

        with self._lock:

            self._ensure_open()

            scene = (
                self._physics.get_rendering_scene()
            )

            return scene.metadata

    def get_asset_manifest(
        self,
    ) -> AssetManifest:

        with self._lock:

            self._ensure_open()

            scene = (
                self._physics.get_rendering_scene()
            )

            return scene.manifest

    def get_rendering_asset(
        self,
        content_hash: str,
    ) -> VisualAsset:

        with self._lock:

            self._ensure_open()

            scene = (
                self._physics.get_rendering_scene()
            )

            return scene.get_asset(
                content_hash
            )

    def get_asset_cache_statistics(
        self,
    ) -> AssetCacheStatistics:

        with self._lock:

            self._ensure_open()

            scene = (
                self._physics.get_rendering_scene()
            )

            return scene.get_cache_statistics()

    def get_scene_revision(
        self,
    ) -> str:

        with self._lock:

            self._ensure_open()

            scene = (
                self._physics.get_rendering_scene()
            )

            return scene.revision

    def get_rendering_snapshot(
        self,
    ) -> RenderingSnapshot:

        with self._lock:

            self._ensure_open()

            scene = (
                self._physics.get_rendering_scene()
            )

            state = self._physics.get_state()

            return create_rendering_snapshot(

                scene_revision=scene.revision,

                simulation_time=state.time,

                step_count=self._clock.step_count,

                status=self._status.value,

                body_positions=state.body_positions,

                body_orientations=state.body_orientations,
            )

    def set_control(
        self,
        control: Sequence[float],
    ) -> None:

        with self._lock:

            self._ensure_healthy()

            self._physics.set_control(control)

    def update_control(
        self,
        update: Callable[
            [PhysicsState],
            Sequence[float],
        ],
    ) -> None:
        """Atomically construct and apply an actuator command.

        The update function receives a consistent physics state
        while the simulation lock is held.

        If command construction or validation fails, the new
        control vector is not applied.

        Update functions must be fast and must not perform
        lifecycle operations, blocking I/O or external calls.
        """

        if not callable(update):
            raise TypeError(
                "Control update must be callable"
            )

        with self._lock:

            self._ensure_healthy()

            state = self._physics.get_state()

            control = update(state)

            self._physics.set_control(control)

    def get_statistics(self) -> SimulationStatistics:

        with self._lock:

            self._ensure_open()

            active_time = self._active_wall_time

            if self._active_since is not None:

                active_time += (
                    perf_counter() - self._active_since
                )

            physics_time = self._physics_wall_time

            steps = self._clock.step_count

            simulation_time = (
                self._clock.simulation_time
            )

            return SimulationStatistics(

                step_count=steps,

                simulation_time=simulation_time,

                active_wall_time=active_time,

                physics_wall_time=physics_time,

                steps_per_second=(
                    steps / active_time
                    if active_time > 0
                    else 0.0
                ),

                realtime_factor=(
                    simulation_time / active_time
                    if active_time > 0
                    else 0.0
                ),

                physics_steps_per_second=(
                    steps / physics_time
                    if physics_time > 0
                    else 0.0
                ),

                mean_physics_step_us=(
                    physics_time / steps * 1e6
                    if steps > 0
                    else 0.0
                ),

                physics_utilisation=(
                    physics_time / active_time
                    if active_time > 0
                    else 0.0
                ),
            )

    def wait_until_stopped(
        self,
        timeout: float | None = None,
    ) -> bool:

        with self._condition:

            return self._condition.wait_for(

                lambda: self._status in (
                    SimulationStatus.STOPPED,
                    SimulationStatus.FAILED,
                    SimulationStatus.CLOSED,
                ),

                timeout=timeout,
            )

    # =========================================================
    # Resource management
    # =========================================================

    def close(self) -> None:

        with self._condition:

            if self._status == SimulationStatus.CLOSED:
                return

            self._shutdown = True

            self._transition(
                SimulationStatus.CLOSED
            )

            self._condition.notify_all()

            thread = self._thread

        if thread is not None:
            thread.join()

        with self._lock:

            self._physics.close()

            self._thread = None

        logger.info("Simulation engine closed")

    def __enter__(self):

        self._ensure_open()

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.close()
