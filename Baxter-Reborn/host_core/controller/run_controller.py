from __future__ import annotations

import argparse
import time

from typing import Dict, Optional

from controller.controller_config import (
    ControllerConfig,
    load_controller_config,
)
from controller.controller_pipeline import ControllerPipeline
from controller.diagnostics import ControllerDiagnostics
from controller.joint_command_publisher import JointCommandPublisher
from controller.pose_receiver import PoseReceiver
from controller.dual_arm_executor import LatestOnlySolver

from controller.retargeting.baxter_arm_model import (
    BaxterArmModel,
    DHParameter,
    JointLimit,
)
from controller.retargeting.human_arm_preprocessor import (
    HumanArmPreprocessor,
)
from controller.retargeting.model_calibration import ModelCalibration
from controller.retargeting.ocra_optimizer import OCRAOptimizer
from controller.retargeting.retargeting_cost import RetargetingCost
from controller.retargeting.experimental_optimizer import (
    ExperimentalIKOptimizer, load_experimental_settings,
)

from communication.robot_state_receiver import (
    RobotStateReceiver,
    RobotStateReceiverSettings,
)

from evaluation.data.recorder import ExperimentRecorder


# =====================================================================
# Per-limb controller chain
# =====================================================================

def build_limb_controllers(
    config: ControllerConfig,
    experimental_settings=None,
    optimizer_factory=None,
) -> tuple[
    Dict[str, HumanArmPreprocessor],
    Dict[str, OCRAOptimizer],
]:
    """
    Build one independent retargeting chain per controlled limb.

    Each limb receives its own:

        BaxterArmModel
        HumanArmPreprocessor
        RetargetingCost
        OCRAOptimizer

    This is important because both the preprocessor and optimiser contain
    temporal state that must not be shared between the two arms.
    """

    preprocessors: Dict[
        str,
        HumanArmPreprocessor,
    ] = {}

    optimizers: Dict[
        str,
        OCRAOptimizer,
    ] = {}

    # -----------------------------------------------------------------
    # Shared DH parameters
    # -----------------------------------------------------------------

    dh_parameters = tuple(
        DHParameter(
            a=parameter.a,
            alpha=parameter.alpha,
            d=parameter.d,
            theta_offset=parameter.theta_offset,
        )
        for parameter in config.robot_model.dh_parameters
    )

    # -----------------------------------------------------------------
    # Shared reduced skeleton indices
    #
    # Order:
    #   shoulder
    #   elbow
    #   wrist
    #   hand
    # -----------------------------------------------------------------

    reduced_skeleton_indices = tuple(
        config.robot_model.reduced_skeleton_indices[
            name
        ]
        for name in (
            "shoulder",
            "elbow",
            "wrist",
            "hand",
        )
    )

    # -----------------------------------------------------------------
    # Build one independent controller chain per limb
    # -----------------------------------------------------------------

    for limb in config.controlled_limbs:
        # -------------------------------------------------------------
        # Limb profile
        # -------------------------------------------------------------

        profile = config.limb_profile(
            limb
        )

        # -------------------------------------------------------------
        # Limb-specific joint limits
        # -------------------------------------------------------------

        joint_limits = {
            "{}_{}".format(
                limb,
                suffix,
            ): JointLimit(
                minimum=(
                    config.robot_model.joint_limits[
                        suffix
                    ].minimum
                ),
                maximum=(
                    config.robot_model.joint_limits[
                        suffix
                    ].maximum
                ),
            )
            for suffix in config.robot_model.joint_suffixes
        }

        # -------------------------------------------------------------
        # Robot model
        # -------------------------------------------------------------

        robot_model = BaxterArmModel(
            limb=limb,

            base_transform=(
                profile.base_transform
            ),

            dh_parameters=(
                dh_parameters
            ),

            joint_limits=(
                joint_limits
            ),

            reduced_skeleton_indices=(
                reduced_skeleton_indices
            ),

            calibration_rotation=(
                config.robot_model.calibration_rotation
            ),

            calibration_translation=(
                config.robot_model.calibration_translation
            ),
        )

        # -------------------------------------------------------------
        # Human-arm preprocessing
        # -------------------------------------------------------------

        human_arm_preprocessor = HumanArmPreprocessor(
            config=config,
            limb=limb,
        )

        # -------------------------------------------------------------
        # Retargeting cost
        # -------------------------------------------------------------

        retargeting_cost = RetargetingCost(
            config,
            robot_model,
        )

        # -------------------------------------------------------------
        # OCRA optimiser
        # -------------------------------------------------------------

        if optimizer_factory is not None:
            if experimental_settings is not None:
                raise ValueError('Independent policy and experimental IK cannot be combined')
            optimizer = optimizer_factory(config, robot_model, retargeting_cost)
        else:
            optimizer_class = (
                OCRAOptimizer if experimental_settings is None else ExperimentalIKOptimizer
            )
            extra = {} if experimental_settings is None else {"settings": experimental_settings}
            optimizer = optimizer_class(
                config=config,
                robot_model=robot_model,
                cost_function=retargeting_cost,
                **extra,
            )

        # -------------------------------------------------------------
        # Store per-limb components
        # -------------------------------------------------------------

        preprocessors[
            limb
        ] = human_arm_preprocessor

        optimizers[
            limb
        ] = optimizer

    return (
        preprocessors,
        optimizers,
    )


# =====================================================================
# Robot-state receiver
# =====================================================================

def build_robot_state_receiver(
    config: ControllerConfig,
    on_state_accepted=None,
) -> Optional[RobotStateReceiver]:
    """
    Build the shared dual-arm measured-state receiver.

    Both left and right robot-state packets arrive on the same UDP port.

    The receiver separates them using packet["limb"].
    """

    if not config.runtime.robot_state_enabled:
        return None

    network = (
        config.network.robot_state_receiver
    )

    expected_joint_names_by_limb = {
        limb: tuple(
            config.joint_names(
                limb
            )
        )
        for limb in config.controlled_limbs
    }

    settings = RobotStateReceiverSettings(
        bind_host=network.bind_host,
        bind_port=network.bind_port,

        socket_timeout_seconds=(
            network.socket_timeout_seconds
        ),

        state_timeout_seconds=(
            network.state_timeout_seconds
        ),

        maximum_packet_size_bytes=(
            network.maximum_packet_size_bytes
        ),

        reject_out_of_order=(
            network.reject_out_of_order
        ),

        require_semantic_points=(
            network.require_semantic_points
        ),

        require_endpoint_pose=(
            network.require_endpoint_pose
        ),

        expected_limbs=tuple(
            config.controlled_limbs
        ),

        expected_joint_names_by_limb=(
            expected_joint_names_by_limb
        ),
    )

    return RobotStateReceiver(
        settings=settings,
        on_state_accepted=on_state_accepted,
    )


# =====================================================================
# Joint-command publisher
# =====================================================================

def build_joint_command_publisher(
    config: ControllerConfig,
) -> JointCommandPublisher:
    """
    Build the shared joint-command UDP publisher.

    Both arms use the same destination port.

    Each packet contains:

        "limb": "left"

    or:

        "limb": "right"
    """

    network = (
        config.network.joint_command_publisher
    )

    return JointCommandPublisher(
        destination_host=network.destination_host,
        destination_port=network.destination_port,
        max_fps=network.max_fps,
        enabled=not config.runtime.dry_run,
    )


# =====================================================================
# Model calibration
# =====================================================================

def build_model_calibrations(
    config: ControllerConfig,
) -> Dict[
    str,
    ModelCalibration,
]:
    """
    Build one calibration object per limb.

    Calibration is normally disabled during basic dual-arm testing.

    IMPORTANT:
        ModelCalibration itself is still one of the remaining modules
        that may require explicit limb support if calibration is enabled.
    """

    if not config.model_calibration.enabled:
        return {}

    calibrations: Dict[
        str,
        ModelCalibration,
    ] = {}

    for limb in config.controlled_limbs:
        # -------------------------------------------------------------
        # Temporary compatibility
        # -------------------------------------------------------------
        #
        # Once ModelCalibration has been converted to explicit limb
        # selection, this should become:
        #
        #     ModelCalibration(
        #         config=config,
        #         limb=limb,
        #     )
        #
        # For now we deliberately stop here rather than silently sharing
        # one calibration object between both arms.
        # -------------------------------------------------------------

        raise RuntimeError(
            "Dual-arm model calibration is not yet converted. "
            "Set model_calibration.enabled: false while bringing "
            "up simultaneous left/right control. "
            "The next calibration update will make this limb-specific."
        )

    return calibrations


# =====================================================================
# Controller construction
# =====================================================================

def build_controller(
    config_path: str,
    experimental_config: Optional[str] = None,
    allow_experimental_motion: bool = False,
    optimizer_factory=None,
    controller_label_override: Optional[str] = None,
) -> tuple[
    PoseReceiver,
    Optional[RobotStateReceiver],
    JointCommandPublisher,
    ControllerDiagnostics,
    ControllerPipeline,
]:
    config = load_controller_config(
        config_path
    )

    experimental_settings = (
        None if experimental_config is None
        else load_experimental_settings(experimental_config)
    )
    if experimental_settings is not None and not config.runtime.dry_run and not allow_experimental_motion:
        raise RuntimeError(
            'Experimental backend requires runtime.dry_run: true, or the explicit '
            '--allow-experimental-motion flag (Gazebo only; NOT validated for physical Baxter).'
        )
    if experimental_settings is not None:
        if (not config.runtime.robot_state_enabled or
            not config.robot_state_control.require_robot_state or
            not config.robot_state_control.clamp_commands_to_measured_state):
            raise RuntimeError(
                'Experimental backend requires fresh P4 feedback and the measured-state '
                'P3 clamp. Enable robot_state_enabled, require_robot_state and '
                'clamp_commands_to_measured_state.'
            )
    if optimizer_factory is not None:
        if experimental_settings is not None:
            raise ValueError('Policy factory cannot be combined with experimental IK')
        if not config.runtime.dry_run and not allow_experimental_motion:
            raise RuntimeError('Independent policy motion requires explicit Gazebo-only opt-in')
        if (not config.runtime.robot_state_enabled or
            not config.robot_state_control.require_robot_state or
            not config.robot_state_control.clamp_commands_to_measured_state or
            config.model_calibration.enabled or not config.scheduling.asynchronous_ocra):
            raise RuntimeError('Policy runtime requires fresh P4, measured-state clamp, '
                               'disabled online calibration and async workers')
    controller_label = (controller_label_override or
                        ('ocra' if experimental_settings is None else experimental_settings.backend))
    experiment_recorder = ExperimentRecorder(
        output_root="data/experiments",
        controller_name=controller_label,
        controller_implementation=(
            "IndependentPoseToActionPolicy" if optimizer_factory is not None else (
                "OCRAOptimizer" if experimental_settings is None else "ExperimentalIKOptimizer")
        ),
        robot_name="baxter",
        environment="simulation",
        controlled_limbs=config.controlled_limbs,
        controller_config_path=config_path,
    )

    # ================================================================
    # Per-limb OCRA chains
    # ================================================================

    (
        human_arm_preprocessors,
        optimizers,
    ) = build_limb_controllers(
        config, experimental_settings=experimental_settings, optimizer_factory=optimizer_factory
    )

    # ================================================================
    # Shared communication
    # ================================================================

    pose_receiver = PoseReceiver(
        config
    )

    robot_state_receiver = (
        build_robot_state_receiver(
            config,
            on_state_accepted=(
                lambda state:
                experiment_recorder.record_robot_state(
                    state.as_dict()
                )
            ),
        )
    )

    joint_publisher = (
        build_joint_command_publisher(
            config
        )
    )

    diagnostics = ControllerDiagnostics(
        config
    )

    # ================================================================
    # Calibration
    # ================================================================

    model_calibrations = (
        build_model_calibrations(
            config
        )
    )

    # ================================================================
    # Controller pipeline
    # ================================================================

    pipeline = ControllerPipeline(
        config=config,

        human_arm_preprocessors=(
            human_arm_preprocessors
        ),

        optimizers=optimizers,

        joint_publisher=(
            joint_publisher
        ),

        diagnostics=diagnostics,

        robot_state_receiver=(
            robot_state_receiver
        ),

        model_calibrations=(
            model_calibrations
        ),
        experiment_recorder=experiment_recorder,
    )

    if (
        config.runtime.reset_calibration_on_start
    ):
        pipeline.reset(
            clear_calibration=True
        )

    return (
        pose_receiver,
        robot_state_receiver,
        joint_publisher,
        diagnostics,
        pipeline,
        experiment_recorder,
    )


# =====================================================================
# Asynchronous dual-arm runtime
# =====================================================================

def _run_async_loop(
    pose_receiver, robot_state_receiver, joint_publisher,
    diagnostics, pipeline, experiment_recorder,
):
    """Keep the command clock independent of both OCRA solves.

    The main thread exclusively owns command publication, safety limiting,
    diagnostics and experiment recording. Worker threads only solve P1 -> P2.
    """
    config = pipeline.config
    interval = 1.0 / config.runtime.update_rate_hz
    state_interval = config.scheduling.robot_state_update_interval_seconds
    idle_sleep = config.scheduling.idle_sleep_seconds
    pipeline.enable_async_ocra()
    solver = LatestOnlySolver(
        limbs=config.controlled_limbs,
        solve=pipeline.solve_limb_candidate,
    )
    solver.start()
    next_tick = time.monotonic()
    next_state_update = next_tick
    last_stats = next_tick
    last_worker_stats = next_tick
    try:
        while True:
            now = time.monotonic()
            # Highest priority: the command executor never waits for OCRA
            # or for a UDP receive timeout.
            if now >= next_tick:
                pipeline.advance_targets()
                if pipeline.pose_is_stale():
                    pipeline.hold_last_command(stale_only=True)
                # Skip missed ticks; never burst old commands to catch up.
                next_tick += interval
                if next_tick <= now:
                    next_tick = now + interval

            if robot_state_receiver is not None and now >= next_state_update:
                pipeline.update_robot_state_and_calibration()
                next_state_update = now + state_interval

            packet = pose_receiver.receive_latest_nowait(
                on_packet=experiment_recorder.record_perception
            )
            if packet is not None:
                if (packet.get("perception_metadata") or {}).get("pose_guard_blocked", False):
                    # Unsafe frame: hold immediately and invalidate any
                    # still-running older worker result for both arms.
                    pipeline.block_unsafe_pose(packet)
                else:
                    solver.submit(packet)

            for candidate in solver.take_completed().values():
                pipeline.commit_limb_candidate(candidate)

            # Runtime stats printing can be relatively expensive; throttle
            # this call independently from the command clock.
            now = time.monotonic()
            if now - last_stats >= 0.25:
                diagnostics.print_runtime_state(
                    runtime_state=pipeline.runtime_state,
                    pose_statistics=pose_receiver.statistics(),
                    robot_state_statistics=(
                        None if robot_state_receiver is None
                        else robot_state_receiver.statistics()
                    ),
                    publisher_statistics=joint_publisher.statistics(),
                )
                last_stats = now
            if now - last_worker_stats >= 5.0:
                print("OCRA worker stats: {}".format(solver.statistics()), flush=True)
                last_worker_stats = now

            if idle_sleep > 0:
                time.sleep(min(idle_sleep, max(0.0, next_tick - time.monotonic())))
    finally:
        alive = solver.stop(timeout=config.optimizer.maximum_runtime_seconds + 1.0)
        if alive:
            print("WARNING: OCRA workers still running at shutdown: {}".format(alive), flush=True)
        print("OCRA worker stats: {}".format(solver.statistics()), flush=True)


# =====================================================================
# Runtime
# =====================================================================

def run(
    config_path: str,
    experimental_config: Optional[str] = None,
    allow_experimental_motion: bool = False,
    optimizer_factory=None,
    controller_label_override: Optional[str] = None,
) -> None:
    (
        pose_receiver,
        robot_state_receiver,
        joint_publisher,
        diagnostics,
        pipeline,
        experiment_recorder,
    ) = build_controller(
        config_path, experimental_config=experimental_config,
        allow_experimental_motion=allow_experimental_motion,
        optimizer_factory=optimizer_factory,
        controller_label_override=controller_label_override,
    )

    config = (
        pipeline.config
    )

    update_interval = (
        1.0
        / config.runtime.update_rate_hz
    )

    robot_state_interval = (
        config.scheduling
        .robot_state_update_interval_seconds
    )

    idle_sleep = (
        config.scheduling
        .idle_sleep_seconds
    )

    last_control_update = 0.0
    last_command_update = 0.0
    last_robot_state_update = 0.0

    try:
        # =============================================================
        # Start measured-state receiver
        # =============================================================

        if robot_state_receiver is not None:
            robot_state_receiver.start()

        limbs_text = ",".join(
            config.controlled_limbs
        )

        print(
            "Controller started | limbs={} | "
            "rate={:.1f} Hz | dry_run={}".format(
                limbs_text,
                config.runtime.update_rate_hz,
                config.runtime.dry_run,
            ),
            flush=True,
        )

        if config.scheduling.asynchronous_ocra:
            print("Asynchronous per-arm OCRA enabled", flush=True)
            _run_async_loop(
                pose_receiver, robot_state_receiver, joint_publisher,
                diagnostics, pipeline, experiment_recorder,
            )
            return

        # =============================================================
        # Legacy synchronous loop (rollback/testing only)
        # =============================================================

        while True:
            now = time.monotonic()

            # ---------------------------------------------------------
            # Robot-state update
            # ---------------------------------------------------------

            if (
                robot_state_receiver is not None
                and (
                    now
                    - last_robot_state_update
                    >= robot_state_interval
                )
            ):
                pipeline.update_robot_state_and_calibration()

                last_robot_state_update = (
                    now
                )

            # ---------------------------------------------------------
            # Human pose receive
            # ---------------------------------------------------------

            # Drain queued UDP frames; optimise only the newest pose.
            # Record all accepted, fresh frames, including those skipped
            # by the slower OCRA loop, for fair P0 evaluation.
            packet = pose_receiver.receive_latest(
                on_packet=experiment_recorder.record_perception
            )

            if packet is not None:
                now = time.monotonic()

                if (
                    now
                    - last_control_update
                    >= update_interval
                ):
                    # -----------------------------------------------------
                    # One call processes BOTH limbs.
                    # -----------------------------------------------------

                    pipeline.process(
                        packet
                    )

                    last_control_update = (
                        now
                    )

            # ---------------------------------------------------------
            # Independent command clock: execute the last accepted P2
            # between P1/OCRA updates. Stale P1 stops target progression.
            # ---------------------------------------------------------

            now = time.monotonic()
            if now - last_command_update >= update_interval:
                pipeline.advance_targets()
                if pipeline.pose_is_stale():
                    pipeline.hold_last_command(stale_only=True)
                last_command_update = now

            # ---------------------------------------------------------
            # Runtime diagnostics
            # ---------------------------------------------------------

            diagnostics.print_runtime_state(
                runtime_state=(
                    pipeline.runtime_state
                ),

                pose_statistics=(
                    pose_receiver.statistics()
                ),

                robot_state_statistics=(
                    None
                    if robot_state_receiver is None
                    else robot_state_receiver.statistics()
                ),

                publisher_statistics=(
                    joint_publisher.statistics()
                ),
            )

            # ---------------------------------------------------------
            # Idle sleep
            # ---------------------------------------------------------

            if (
                packet is None
                and idle_sleep > 0.0
            ):
                time.sleep(
                    idle_sleep
                )

    except KeyboardInterrupt:
        print(
            "Controller stopped by user.",
            flush=True,
        )

    finally:
        diagnostics.record_event(
            event="controller_shutdown",
            runtime_state=(
                pipeline.runtime_state
            ),
        )

        if robot_state_receiver is not None:
            robot_state_receiver.close()

        pose_receiver.close()

        joint_publisher.close()

        diagnostics.close()

        experiment_recorder.close()


# =====================================================================
# CLI
# =====================================================================

def parse_arguments(
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the host-side dual-arm "
            "human-to-Baxter controller."
        )
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to controller.yaml.",
    )

    parser.add_argument(
        '--experimental-config', default=None,
        help='Optional config/experimental_ik.yaml; otherwise OCRA remains the default.',
    )
    parser.add_argument(
        '--allow-experimental-motion', action='store_true',
        help='Explicitly permit experimental commands when dry_run=false. GAZEBO ONLY.',
    )
    return parser.parse_args()


def main(
) -> None:
    arguments = (
        parse_arguments()
    )

    run(
        arguments.config, experimental_config=arguments.experimental_config,
        allow_experimental_motion=arguments.allow_experimental_motion,
    )


if __name__ == "__main__":
    main()