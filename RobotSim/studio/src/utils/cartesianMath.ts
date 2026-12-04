import {
    Euler,
    Quaternion as ThreeQuaternion,
    Vector3 as ThreeVector3,
} from "three";

import type {
    Vector3,
    Quaternion,
} from "../types/robotsim";

import type { Pose } from "../types/kinematics";

export const DEG_TO_RAD = Math.PI / 180;
export const RAD_TO_DEG = 180 / Math.PI;

export function identityPose(): Pose {
    return {
        position: [0, 0, 0],
        orientation: [0, 0, 0, 1],
    };
}

export function clonePose(pose: Pose): Pose {
    return {
        position: [...pose.position] as Vector3,
        orientation: [...pose.orientation] as Quaternion,
    };
}

function toVector(value: Vector3): ThreeVector3 {
    return new ThreeVector3(
        value[0],
        value[1],
        value[2],
    );
}

function toQuaternion(
    value: Quaternion,
): ThreeQuaternion {
    return new ThreeQuaternion(
        value[0],
        value[1],
        value[2],
        value[3],
    ).normalize();
}

function fromVector(value: ThreeVector3): Vector3 {
    return [value.x, value.y, value.z];
}

function fromQuaternion(
    value: ThreeQuaternion,
): Quaternion {
    return [value.x, value.y, value.z, value.w];
}

export function composePoses(
    first: Pose,
    second: Pose,
): Pose {
    const q1 = toQuaternion(first.orientation);
    const q2 = toQuaternion(second.orientation);

    const position = toVector(second.position)
        .applyQuaternion(q1)
        .add(toVector(first.position));

    const orientation = q1.multiply(q2).normalize();

    return {
        position: fromVector(position),
        orientation: fromQuaternion(orientation),
    };
}

export function inversePose(pose: Pose): Pose {
    const orientation =
        toQuaternion(pose.orientation).invert();

    const position = toVector(pose.position)
        .negate()
        .applyQuaternion(orientation);

    return {
        position: fromVector(position),
        orientation: fromQuaternion(orientation),
    };
}

export function relativePose(
    reference: Pose,
    target: Pose,
): Pose {
    return composePoses(
        inversePose(reference),
        target,
    );
}

/**
 * Roll, pitch and yaw using R = Rz(yaw) Ry(pitch) Rx(roll).
 */
export function quaternionToRPY(
    orientation: Quaternion,
): Vector3 {
    const euler = new Euler().setFromQuaternion(
        toQuaternion(orientation),
        "ZYX",
    );

    return [euler.x, euler.y, euler.z];
}

export function rpyToQuaternion(
    rpy: Vector3,
): Quaternion {
    const euler = new Euler(
        rpy[0],
        rpy[1],
        rpy[2],
        "ZYX",
    );

    return fromQuaternion(
        new ThreeQuaternion()
            .setFromEuler(euler)
            .normalize(),
    );
}

export function positionDistance(
    first: Pose,
    second: Pose,
): number {
    return toVector(first.position)
        .distanceTo(toVector(second.position));
}

export function orientationDistance(
    first: Pose,
    second: Pose,
): number {
    return toQuaternion(first.orientation)
        .angleTo(toQuaternion(second.orientation));
}

export function translatePose(
    pose: Pose,
    delta: Vector3,
    frame: "reference" | "tool",
): Pose {
    const displacement = toVector(delta);

    if (frame === "tool") {
        displacement.applyQuaternion(
            toQuaternion(pose.orientation),
        );
    }

    return {
        position: fromVector(
            toVector(pose.position).add(displacement),
        ),
        orientation: [...pose.orientation] as Quaternion,
    };
}

export function rotatePose(
    pose: Pose,
    deltaRPY: Vector3,
    frame: "reference" | "tool",
): Pose {
    const current = toQuaternion(pose.orientation);

    const delta = toQuaternion(
        rpyToQuaternion(deltaRPY),
    );

    const orientation = frame === "tool"
        ? current.multiply(delta)
        : delta.multiply(current);

    return {
        position: [...pose.position] as Vector3,
        orientation: fromQuaternion(
            orientation.normalize(),
        ),
    };
}

export function isValidPose(pose: Pose): boolean {
    return (
        pose.position.length === 3
        && pose.orientation.length === 4
        && pose.position.every(Number.isFinite)
        && pose.orientation.every(Number.isFinite)
        && Math.hypot(...pose.orientation) > 1e-12
    );
}
