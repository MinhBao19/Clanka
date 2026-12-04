import { api } from "../api/client";

import type {
    RobotState,
} from "../types/robotsim";

import type {
    Pose,
    IKResult,
    IKOptions,
    JacobianResult,
    KinematicsCapabilities,
    InverseKinematicsRequest,
} from "../types/kinematics";

import {
    composePoses,
    relativePose,
    identityPose,
    isValidPose,
} from "../utils/cartesianMath";

export interface CartesianConfiguration {
    body: string;
    referenceBody: string | null;
    tool: Pose;
    jointNames: string[];
    target: Pose;
    options: IKOptions;
}

export interface CartesianSolution {
    result: IKResult;
    configurationKey: string;
    seed: Record<string, number>;
    capturedTime: number;
}

export function configurationKey(
    configuration: CartesianConfiguration,
): string {
    return JSON.stringify(configuration);
}

export function captureScalarJoints(
    state: RobotState,
    names: string[],
): Record<string, number> {
    const positions: Record<string, number> = {};

    for (const name of names) {
        const value = state.joints[name]?.position;

        if (
            typeof value !== "number"
            || !Number.isFinite(value)
        ) {
            throw new Error(
                `No scalar position available for ${name}`,
            );
        }

        positions[name] = value;
    }

    return positions;
}

export function getCurrentCartesianPose(
    state: RobotState | null | undefined,
    body: string,
    referenceBody: string | null,
    tool: Pose = identityPose(),
): Pose | null {
    if (!state) return null;

    const bodyPose = state.bodies[body];

    if (!bodyPose) return null;

    const worldPose = composePoses(bodyPose, tool);

    if (referenceBody === null) {
        return worldPose;
    }

    const reference = state.bodies[referenceBody];

    if (!reference) return null;

    return relativePose(reference, worldPose);
}

export function validateConfiguration(
    configuration: CartesianConfiguration,
): void {
    if (!configuration.body) {
        throw new Error("Select a target body.");
    }

    if (
        configuration.referenceBody
        === configuration.body
    ) {
        throw new Error(
            "Target and reference bodies must differ.",
        );
    }

    if (configuration.jointNames.length === 0) {
        throw new Error(
            "Select at least one unlocked joint.",
        );
    }

    if (
        !isValidPose(configuration.target)
        || !isValidPose(configuration.tool)
    ) {
        throw new Error("Invalid Cartesian pose.");
    }

    const options = configuration.options;

    for (const [name, value] of Object.entries(options)) {
        if (name === "mode") continue;

        if (
            typeof value !== "number"
            || !Number.isFinite(value)
            || value <= 0
        ) {
            throw new Error(
                `Invalid solver option: ${name}`,
            );
        }
    }

    if (
        !Number.isInteger(options.max_iterations)
        || options.max_iterations > 1000
    ) {
        throw new Error(
            "Maximum iterations must be an integer from 1 to 1000.",
        );
    }

    if (
        !Number.isInteger(options.max_backtracking_steps)
        || options.max_backtracking_steps > 32
    ) {
        throw new Error(
            "Backtracking steps must be an integer from 1 to 32.",
        );
    }

    if (
        options.minimum_step >= options.max_joint_step
    ) {
        throw new Error(
            "Minimum step must be smaller than maximum joint step.",
        );
    }
}

export function getSolutionInvalidReason(
    solution: CartesianSolution | null,
    configuration: CartesianConfiguration,
    state: RobotState | null | undefined,
    locked: ReadonlySet<string>,
    positionTolerance = 0.01,
): string | null {
    if (!solution) {
        return "No IK solution.";
    }

    if (!solution.result.success) {
        return "IK has not converged.";
    }

    if (
        solution.configurationKey
        !== configurationKey(configuration)
    ) {
        return "Cartesian configuration has changed.";
    }

    if (!state) {
        return "Robot state unavailable.";
    }

    if (state.time < solution.capturedTime) {
        return "Simulation time has reset.";
    }

    for (const name of Object.keys(
        solution.result.joint_positions,
    )) {
        if (locked.has(name)) {
            return `Joint ${name} is locked.`;
        }
    }

    for (const [name, seed] of Object.entries(
        solution.seed,
    )) {
        const current = state.joints[name]?.position;

        if (
            typeof current !== "number"
            || !Number.isFinite(current)
        ) {
            return `Joint ${name} is unavailable.`;
        }

        if (
            Math.abs(current - seed)
            > positionTolerance
        ) {
            return "Robot configuration changed. Solve again.";
        }
    }

    return null;
}

export class CartesianController {
    constructor(
        private readonly robotName: string,
    ) {}

    capabilities(): Promise<KinematicsCapabilities> {
        return api.kinematicsCapabilities(
            this.robotName,
        );
    }

    async solve(
        configuration: CartesianConfiguration,
        state: RobotState,
    ): Promise<CartesianSolution> {
        validateConfiguration(configuration);

        const seed = captureScalarJoints(
            state,
            configuration.jointNames,
        );

        const payload: InverseKinematicsRequest = {
            body: configuration.body,
            reference_body: configuration.referenceBody,
            target: configuration.target,
            tool: configuration.tool,
            joint_names: configuration.jointNames,
            initial_positions: seed,
            options: configuration.options,
        };

        const key = configurationKey(configuration);

        const result = await api.inverseKinematics(
            this.robotName,
            payload,
        );

        return {
            result,
            configurationKey: key,
            seed,
            capturedTime: state.time,
        };
    }

    jacobian(
        configuration: CartesianConfiguration,
    ): Promise<JacobianResult> {
        if (configuration.jointNames.length === 0) {
            throw new Error("No joints selected.");
        }

        return api.jacobian(
            this.robotName,
            {
                body: configuration.body,
                reference_body:
                    configuration.referenceBody,
                tool: configuration.tool,
                joint_names:
                    configuration.jointNames,
            },
        );
    }
}
