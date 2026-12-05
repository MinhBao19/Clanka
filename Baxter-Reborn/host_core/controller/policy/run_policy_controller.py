"""Independent Pose-to-Action runtime; OCRA code remains unchanged.

From host_core:
    python -m controller.policy.run_policy_controller --config config/controller.yaml \\
        --policy-config config/policy_controller.yaml

The controller.yaml runtime.dry_run value is honoured. Non-dry-run requires
--allow-gazebo-motion; ensure the ROS destination is GAZEBO, not hardware.
"""
from __future__ import annotations
import argparse
from controller.controller_config import load_controller_config
from controller.run_controller import run
from controller.policy.settings import load_policy_settings
from controller.policy.policy_adapter import PoseToActionAdapter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--policy-config', default='config/policy_controller.yaml')
    p.add_argument('--allow-gazebo-motion', action='store_true',
                   help='Explicitly enable experimental UDP commands to Gazebo ONLY')
    args = p.parse_args()
    settings = load_policy_settings(args.policy_config)
    config = load_controller_config(args.config)
    if not config.runtime.robot_state_enabled or not config.robot_state_control.require_robot_state or not config.robot_state_control.clamp_commands_to_measured_state:
        p.error('Policy runtime requires robot_state_enabled, require_robot_state, measured-state clamp')
    if config.model_calibration.enabled:
        p.error('Policy runtime requires model_calibration.enabled: false')
    if not config.scheduling.asynchronous_ocra:
        p.error('Policy runtime requires scheduling.asynchronous_ocra: true (generic per-limb workers)')
    if not config.runtime.dry_run and not args.allow_gazebo_motion:
        p.error('Non-dry-run policy requires --allow-gazebo-motion; GAZEBO ONLY')
    print('Independent policy: {} | dry_run={} | limbs={}'.format(
        settings.backend, config.runtime.dry_run, ','.join(config.controlled_limbs)), flush=True)
    run(args.config, allow_experimental_motion=args.allow_gazebo_motion,
        optimizer_factory=lambda cfg, model, cost: PoseToActionAdapter(cfg, model, cost, settings),
        controller_label_override='pose_to_action_' + settings.backend)


if __name__ == '__main__':
    main()
