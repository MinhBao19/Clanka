import type {
    IKOptions,
} from "../types/kinematics";

import {
    CartesianNumericField,
} from "./CartesianPoseEditor";

import {
    DEG_TO_RAD,
    RAD_TO_DEG,
} from "../utils/cartesianMath";

interface Props {
    options: IKOptions;
    defaults: IKOptions;
    disabled?: boolean;
    onChange: (options: IKOptions) => void;
}

type NumericOption = Exclude<
    keyof IKOptions,
    "mode"
>;

interface Setting {
    key: NumericOption;
    label: string;
    description: string;
    decimals: number;
    step: number;
    scale?: number;
}

const SETTINGS: Setting[] = [
    {
        key: "max_iterations",
        label: "Maximum iterations",
        description: "Maximum numerical solver iterations.",
        decimals: 0,
        step: 10,
    },
    {
        key: "damping",
        label: "Damping",
        description: "Regularisation near singular configurations.",
        decimals: 5,
        step: 0.001,
    },
    {
        key: "position_tolerance",
        label: "Position tolerance (mm)",
        description: "Required translational accuracy.",
        decimals: 4,
        step: 0.01,
        scale: 1000,
    },
    {
        key: "orientation_tolerance",
        label: "Rotation tolerance (°)",
        description: "Required orientation accuracy.",
        decimals: 4,
        step: 0.01,
        scale: RAD_TO_DEG,
    },
    {
        key: "position_weight",
        label: "Position weight",
        description: "Relative weighting of translation error.",
        decimals: 3,
        step: 0.1,
    },
    {
        key: "orientation_weight",
        label: "Rotation weight",
        description: "Relative weighting of rotation error.",
        decimals: 3,
        step: 0.1,
    },
    {
        key: "max_joint_step",
        label: "Maximum joint step",
        description: "Maximum native joint increment per iteration.",
        decimals: 4,
        step: 0.01,
    },
    {
        key: "minimum_step",
        label: "Minimum step",
        description: "Solver stagnation threshold.",
        decimals: 10,
        step: 1e-9,
    },
    {
        key: "max_backtracking_steps",
        label: "Backtracking steps",
        description: "Maximum line-search reductions.",
        decimals: 0,
        step: 1,
    },
];

export default function IKSolverSettings({
    options,
    defaults,
    disabled = false,
    onChange,
}: Props) {
    function update(
        key: NumericOption,
        value: number,
    ) {
        onChange({
            ...options,
            [key]: value,
        });
    }

    return (
        <div className="cartesian-section-content">
            <div className="cartesian-information">
                Damped least squares
            </div>

            {SETTINGS.map(setting => (
                <label
                    className="cartesian-setting-row"
                    key={setting.key}
                    title={setting.description}
                >
                    <span>{setting.label}</span>

                    <CartesianNumericField
                        value={
                            options[setting.key]
                            * (setting.scale ?? 1)
                        }
                        decimals={setting.decimals}
                        step={setting.step}
                        disabled={disabled}
                        onChange={value => update(
                            setting.key,
                            value / (setting.scale ?? 1),
                        )}
                    />
                </label>
            ))}

            <button
                className="cartesian-secondary-button"
                disabled={disabled}
                onClick={() => onChange({
                    ...defaults,
                    mode: options.mode,
                })}
            >
                Restore solver defaults
            </button>
        </div>
    );
}
