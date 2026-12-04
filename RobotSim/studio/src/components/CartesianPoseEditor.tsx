import {
    useEffect,
    useState,
} from "react";

import type {
    Vector3,
} from "../types/robotsim";

import type {
    Pose,
    IKMode,
} from "../types/kinematics";

import {
    DEG_TO_RAD,
    RAD_TO_DEG,
    quaternionToRPY,
    rpyToQuaternion,
} from "../utils/cartesianMath";

interface NumericFieldProps {
    value: number;
    onChange: (value: number) => void;
    disabled?: boolean;
    decimals?: number;
    step?: number;
}

export function CartesianNumericField({
    value,
    onChange,
    disabled = false,
    decimals = 4,
    step = 0.01,
}: NumericFieldProps) {
    const [draft, setDraft] = useState(
        value.toFixed(decimals),
    );

    const [editing, setEditing] = useState(false);

    useEffect(() => {
        if (!editing) {
            setDraft(value.toFixed(decimals));
        }
    }, [value, decimals, editing]);

    function commit() {
        const parsed = Number(draft);

        if (
            draft.trim() !== ""
            && Number.isFinite(parsed)
        ) {
            onChange(parsed);
        } else {
            setDraft(value.toFixed(decimals));
        }

        setEditing(false);
    }

    return (
        <input
            className="cartesian-number-input"
            type="number"
            step={step}
            value={draft}
            disabled={disabled}
            onFocus={() => setEditing(true)}
            onChange={event => {
                setDraft(event.target.value);
            }}
            onBlur={commit}
            onKeyDown={event => {
                if (event.key === "Enter") {
                    event.currentTarget.blur();
                }

                if (event.key === "Escape") {
                    setDraft(value.toFixed(decimals));
                    setEditing(false);
                }
            }}
        />
    );
}

interface CartesianPoseEditorProps {
    value: Pose;
    current?: Pose | null;
    onChange: (pose: Pose) => void;
    mode?: IKMode;
    disabled?: boolean;
    showCurrent?: boolean;
}

const POSITION_LABELS = [
    "X (m)",
    "Y (m)",
    "Z (m)",
];

const ORIENTATION_LABELS = [
    "Roll (°)",
    "Pitch (°)",
    "Yaw (°)",
];

export default function CartesianPoseEditor({
    value,
    current = null,
    onChange,
    mode = "pose",
    disabled = false,
    showCurrent = true,
}: CartesianPoseEditorProps) {
    const rpy = quaternionToRPY(value.orientation);

    const currentRPY = current
        ? quaternionToRPY(current.orientation)
        : null;

    function updatePosition(
        index: number,
        next: number,
    ) {
        const position =
            [...value.position] as Vector3;

        position[index] = next;

        onChange({
            ...value,
            position,
        });
    }

    function updateOrientation(
        index: number,
        degrees: number,
    ) {
        const angles = [...rpy] as Vector3;

        angles[index] = degrees * DEG_TO_RAD;

        onChange({
            ...value,
            orientation: rpyToQuaternion(angles),
        });
    }

    return (
        <div className="cartesian-pose-editor">
            <div className={
                "cartesian-pose-table "
                + (!showCurrent ? "without-current" : "")
            }>
                <span className="cartesian-column-title">
                    Axis
                </span>

                {showCurrent && (
                    <span className="cartesian-column-title">
                        Current
                    </span>
                )}

                <span className="cartesian-column-title">
                    Target
                </span>

                {POSITION_LABELS.map((label, index) => (
                    <PoseRow
                        key={label}
                        label={label}
                        current={current?.position[index]}
                        target={value.position[index]}
                        showCurrent={showCurrent}
                        disabled={
                            disabled
                            || mode === "orientation"
                        }
                        decimals={4}
                        step={0.01}
                        onChange={next =>
                            updatePosition(index, next)
                        }
                    />
                ))}

                {ORIENTATION_LABELS.map((label, index) => (
                    <PoseRow
                        key={label}
                        label={label}
                        current={currentRPY
                            ? currentRPY[index] * RAD_TO_DEG
                            : undefined
                        }
                        target={rpy[index] * RAD_TO_DEG}
                        showCurrent={showCurrent}
                        disabled={
                            disabled
                            || mode === "position"
                        }
                        decimals={2}
                        step={1}
                        onChange={next =>
                            updateOrientation(index, next)
                        }
                    />
                ))}
            </div>
        </div>
    );
}

interface PoseRowProps {
    label: string;
    current?: number;
    target: number;
    showCurrent: boolean;
    disabled: boolean;
    decimals: number;
    step: number;
    onChange: (value: number) => void;
}

function PoseRow({
    label,
    current,
    target,
    showCurrent,
    disabled,
    decimals,
    step,
    onChange,
}: PoseRowProps) {
    return (
        <>
            <span className="cartesian-axis-label">
                {label}
            </span>

            {showCurrent && (
                <span className="cartesian-measured-value">
                    {current === undefined
                        ? "—"
                        : current.toFixed(decimals)
                    }
                </span>
            )}

            <CartesianNumericField
                value={target}
                disabled={disabled}
                decimals={decimals}
                step={step}
                onChange={onChange}
            />
        </>
    );
}
