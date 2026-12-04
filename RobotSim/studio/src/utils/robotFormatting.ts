import type {
    JointInfo,
    Quaternion,
} from "../types/robotsim";

import type {
    AngularUnit,
} from "../control/jointUnits";

import {
    getJointUnit,
    toDisplayValue,
} from "../control/jointUnits";

export function formatNumber(
    value: number | null | undefined,
    precision = 4,
): string {
    if (
        value === null
        || value === undefined
        || !Number.isFinite(value)
    ) {
        return "—";
    }

    const threshold = 0.5 * Math.pow(10, -precision);

    if (Math.abs(value) < threshold) {
        return (0).toFixed(precision);
    }

    if (Math.abs(value) >= 1e6) {
        return value.toExponential(3);
    }

    return value.toFixed(precision);
}

export function formatVector(
    values: readonly number[] | null | undefined,
    precision = 4,
): string {
    if (!values) return "—";

    return `[${values.map(
        value => formatNumber(value, precision),
    ).join(", ")}]`;
}

export function formatRange(
    range: readonly number[] | null | undefined,
    precision = 3,
): string {
    if (!range || range.length !== 2) {
        return "Unlimited";
    }

    return `${formatNumber(range[0], precision)}`
        + ` to ${formatNumber(range[1], precision)}`;
}

export function formatJointMeasurement(
    value: number | number[] | undefined,
    joint: JointInfo,
    angularUnit: AngularUnit,
    derivative: 0 | 1 | 2 = 0,
): string {
    if (value === undefined) return "—";

    // Multi-DOF joints may contain mixed quantities.
    // Preserve their native representation.
    if (Array.isArray(value)) {
        return formatVector(value);
    }

    const converted = toDisplayValue(
        value,
        joint,
        angularUnit,
    );

    const unit = getJointUnit(joint, angularUnit);

    const suffix =
        derivative === 1
            ? "/s"
            : derivative === 2
                ? "/s²"
                : "";

    return `${formatNumber(converted)} ${unit}${suffix}`;
}

export function quaternionToEuler(
    quaternion: Quaternion,
): [number, number, number] {
    let [x, y, z, w] = quaternion;

    const norm = Math.hypot(x, y, z, w);

    if (!Number.isFinite(norm) || norm < 1e-12) {
        return [NaN, NaN, NaN];
    }

    x /= norm;
    y /= norm;
    z /= norm;
    w /= norm;

    // Roll: rotation around X.
    const roll = Math.atan2(
        2 * (w * x + y * z),
        1 - 2 * (x * x + y * y),
    );

    // Pitch: rotation around Y.
    const sinPitch = 2 * (w * y - z * x);

    const pitch = Math.asin(
        Math.max(-1, Math.min(1, sinPitch)),
    );

    // Yaw: rotation around Z.
    const yaw = Math.atan2(
        2 * (w * z + x * y),
        1 - 2 * (y * y + z * z),
    );

    return [roll, pitch, yaw];
}

export function formatOrientation(
    quaternion: Quaternion,
    representation: "quaternion" | "euler",
    angularUnit: AngularUnit,
): string {
    if (representation === "quaternion") {
        return formatVector(quaternion, 4);
    }

    const euler = quaternionToEuler(quaternion);

    const scale =
        angularUnit === "deg"
            ? 180 / Math.PI
            : 1;

    return formatVector(
        euler.map(value => value * scale),
        3,
    ) + ` ${angularUnit}`;
}

export function getRangeFraction(
    value: number,
    range: readonly number[] | null,
): number | null {
    if (!range || range.length !== 2) {
        return null;
    }

    const [minimum, maximum] = range;

    if (
        !Number.isFinite(value)
        || maximum <= minimum
    ) {
        return null;
    }

    return Math.max(
        0,
        Math.min(
            1,
            (value - minimum) / (maximum - minimum),
        ),
    );
}

export function isOutsideRange(
    value: number,
    range: readonly number[] | null,
    tolerance = 1e-6,
): boolean {
    if (!range || range.length !== 2) {
        return false;
    }

    return value < range[0] - tolerance
        || value > range[1] + tolerance;
}
