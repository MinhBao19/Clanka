import type {
    Vector3,
    Quaternion,
} from "./robotsim";

export interface Pose {
    position: Vector3;
    orientation: Quaternion;
}

export type IKMode =
    | "position"
    | "orientation"
    | "pose";

export type IKStatus =
    | "converged"
    | "max_iterations"
    | "stalled";

export interface IKOptions {
    mode: IKMode;
    max_iterations: number;
    damping: number;
    position_tolerance: number;
    orientation_tolerance: number;
    position_weight: number;
    orientation_weight: number;
    max_joint_step: number;
    minimum_step: number;
    max_backtracking_steps: number;
}

export interface KinematicsCapabilities {
    robot_name: string;
    snapshot_time: number;
    operations: string[];
    body_names: string[];
    joint_names: string[];
    scalar_joint_names: string[];
    controllable_joint_names: string[];
    default_ik_joint_names: string[];

    reference_frames: {
        world: null;
        robot_bodies: string[];
    };

    coordinate_system: {
        handedness: string;
        up_axis: string;
        length_unit: string;
        angle_unit: string;
        quaternion_order: string;
        native_joint_quaternion_order: string;
    };

    jacobian: {
        row_order: string[];
        default_joint_selection: string;
        multi_dof_supported: boolean;
    };

    inverse_kinematics: {
        solver: string;
        modes: IKMode[];
        scalar_joints_only: boolean;
        joint_limits_supported: boolean;
        collision_aware: boolean;
        default_options: IKOptions;
        available_option_names: string[];
        maximum_api_iterations: number;
    };

    tool_offsets_supported: boolean;
    modifies_simulation: boolean;
}

export interface ForwardKinematicsRequest {
    body: string;
    reference_body?: string | null;
    joint_positions?: Record<string, number | number[]>;
    tool?: Pose | null;
    enforce_limits?: boolean;
}

export interface ForwardKinematicsResult {
    robot_name: string;
    body_name: string;
    reference_body: string | null;
    pose: Pose;
    world_pose: Pose;
    tool: Pose;
    snapshot_time: number;
}

export interface ForwardAllRequest {
    reference_body?: string | null;
    joint_positions?: Record<string, number | number[]>;
    enforce_limits?: boolean;
}

export interface ForwardAllResult {
    robot_name: string;
    reference_body: string | null;
    snapshot_time: number;
    poses: Record<string, Pose>;
}

export interface JacobianRequest
    extends ForwardKinematicsRequest {
    joint_names?: string[];
}

export interface JacobianColumn {
    joint_name: string;
    local_dof_index: number;
    global_dof_index: number;
}

export interface JacobianDiagnostics {
    rows: number;
    columns: number;
    rank: number;
    singular_values: number[];
    minimum_singular_value: number;
    maximum_singular_value: number;
    condition_number: number | null;
    rank_deficient: boolean;
    full_row_rank: boolean;
}

export interface JacobianResult {
    robot_name: string;
    body_name: string;
    reference_body: string | null;
    tool: Pose;
    pose: Pose;

    columns: JacobianColumn[];

    linear: number[][];
    angular: number[][];
    matrix: number[][];

    shape: [number, number];
    joint_names: string[];
    dof_count: number;
    snapshot_time: number;

    diagnostics: {
        full: JacobianDiagnostics;
        linear: JacobianDiagnostics;
        angular: JacobianDiagnostics;
    };
}

export interface InverseKinematicsRequest {
    body: string;
    target: Pose;
    reference_body?: string | null;
    tool?: Pose | null;
    joint_names?: string[];
    initial_positions?: Record<string, number>;
    options?: Partial<IKOptions>;
}

export interface IKIteration {
    iteration: number;
    position_error: number;
    orientation_error: number;
    weighted_error: number;
    step_norm: number;
}

export interface IKResult {
    robot_name: string;
    body_name: string;
    reference_body: string | null;

    status: IKStatus;
    success: boolean;
    mode: IKMode;

    target: Pose;
    achieved: Pose;
    tool: Pose;

    joint_positions: Record<string, number>;

    iterations: number;
    position_error: number;
    orientation_error: number;
    weighted_error: number;

    elapsed_seconds: number;
    elapsed_ms: number;
    snapshot_time: number;

    history: IKIteration[];
}
