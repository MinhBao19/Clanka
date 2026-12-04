import type { JointInfo } from "../types/robotsim";

export type AngularUnit = "rad" | "deg";

export type CommandMode = "release" | "live";

export function isAngularJoint(joint: JointInfo): boolean {
    return joint.type === "revolute"
        || joint.type === "continuous";
}

export function getJointUnit(
    joint: JointInfo,
    angularUnit: AngularUnit,
): string {
    if (joint.type === "prismatic") return "m";
    if (isAngularJoint(joint)) return angularUnit;
    return "";
}

export function toDisplayValue(
    value: number,
    joint: JointInfo,
    angularUnit: AngularUnit,
): number {
    if (isAngularJoint(joint) && angularUnit === "deg") {
        return value * 180 / Math.PI;
    }

    return value;
}

export function fromDisplayValue(
    value: number,
    joint: JointInfo,
    angularUnit: AngularUnit,
): number {
    if (isAngularJoint(joint) && angularUnit === "deg") {
        return value * Math.PI / 180;
    }

    return value;
}

export function getDisplayPrecision(
    joint: JointInfo,
    angularUnit: AngularUnit,
): number {
    if (joint.type === "prismatic") return 4;
    if (angularUnit === "deg") return 2;
    return 3;
}

export function formatJointValue(
    value: number,
    joint: JointInfo,
    angularUnit: AngularUnit,
): string {
    return toDisplayValue(
        value,
        joint,
        angularUnit,
    ).toFixed(
        getDisplayPrecision(joint, angularUnit),
    );
}

export function getJointRange(
    joint: JointInfo,
    reference = 0,
): [number, number] {
    if (joint.limited && joint.position_range) {
        return joint.position_range;
    }

    // Display window only, not a physical joint limit.
    const span = joint.type === "prismatic"
        ? 1
        : 2 * Math.PI;

    return [
        reference - span,
        reference + span,
    ];
}

export function isValidJointTarget(
    joint: JointInfo,
    value: number,
): boolean {
    if (!Number.isFinite(value)) return false;

    if (joint.limited && joint.position_range) {
        const [minimum, maximum] = joint.position_range;

        return value >= minimum && value <= maximum;
    }

    return true;
}

export function getJointLimitFraction(
    joint: JointInfo,
    value: number,
): number | null {
    if (!joint.limited || !joint.position_range) {
        return null;
    }

    const [minimum, maximum] = joint.position_range;
    const span = maximum - minimum;

    if (span <= 0) return null;

    return Math.max(
        0,
        Math.min(1, (value - minimum) / span),
    );
}

export function isNearJointLimit(
    joint: JointInfo,
    value: number,
    threshold = 0.05,
): boolean {
    const fraction = getJointLimitFraction(joint, value);

    if (fraction === null) return false;

    return fraction <= threshold
        || fraction >= 1 - threshold;
}
