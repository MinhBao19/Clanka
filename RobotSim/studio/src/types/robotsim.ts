export type Vector3 = [
    number,
    number,
    number,
];

export type Quaternion = [
    number,
    number,
    number,
    number,
];

export type Colour = [
    number,
    number,
    number,
    number,
];


export type SimulationMode =

    | "realtime"

    | "accelerated"

    | "fixed_step";


export type SimulationStatus =

    | "ready"

    | "running"

    | "paused"

    | "stopped"

    | "failed"

    | "closed";


export interface SimulationStatistics {

    step_count: number;

    simulation_time: number;

    active_wall_time: number;

    physics_wall_time: number;

    steps_per_second: number;

    realtime_factor: number;

    physics_steps_per_second: number;

    mean_physics_step_us: number;

    physics_utilisation: number;
}


export interface SimulationInfo {

    status: SimulationStatus;

    mode: SimulationMode;

    statistics: SimulationStatistics;

    model: {

        name: string;

        timestep: number;

        body_count: number;

        joint_count: number;

        actuator_count: number;

        geometry_count: number;
    };

    robot_names: string[];
}


export interface Entity {

    id: string;

    name: string;

    type: string;

    namespace: string;

    position: Vector3;

    orientation: Quaternion;

    body_names: string[];

    joint_names: string[];

    actuator_names: string[];

    root_body_name: string | null;
}


export interface SceneInfo {

    name: string;

    revision: string;

    entity_count: number;

    entities: Entity[];

    robot_names: string[];
}


export interface GeometryInfo {

    id: number;

    name: string;

    type: string;

    body_id: number;

    body_name: string;

    group: number;

    position: Vector3;

    orientation: Quaternion;

    size: Vector3;

    rgba: Colour;

    material_id: number | null;

    mesh_id: number | null;

    heightfield_id: number | null;

    collision_type: number;

    collision_affinity: number;

    cast_shadow: boolean;
}


export interface ResolvedMaterial {

    rgba: Colour;

    metallic: number;

    roughness: number;

    emission: number;

    specular: number;

    texture_ids: (number | null)[];

    texture_repeat: [number, number];

    texture_uniform: boolean;
}


export interface RenderingMetadata {

    model_name: string;

    scene_revision: string;

    geometries: GeometryInfo[];

    meshes: unknown[];

    materials: unknown[];

    textures: unknown[];

    resolved_materials: Record<
        string,
        ResolvedMaterial
    >;
}


export interface AssetReference {

    source_id: number;

    source_name: string;

    asset_type: "mesh" | "texture";

    content_hash: string;

    byte_count: number;
}


export interface AssetManifest {

    scene_revision: string;

    meshes: AssetReference[];

    textures: AssetReference[];

    reference_count: number;

    unique_asset_count: number;

    total_byte_count: number;

    unique_byte_count: number;
}


export interface ArrayDescriptor {

    dtype: string;

    shape: number[];

    byte_count: number;
}


export interface AssetDescriptor {

    type: "mesh" | "texture";

    content_hash: string;

    byte_count: number;

    arrays: Record<string, ArrayDescriptor>;
}


export interface RenderingFrame {

    sceneRevision: string;

    stepCount: bigint;

    simulationTime: number;

    bodyCount: number;

    transforms: Float32Array;
}


export interface JointInfo {
    id: number;
    name: string;

    type:
        | "revolute"
        | "continuous"
        | "prismatic"
        | "ball"
        | "floating";

    body_id: number;
    body_name: string;

    qpos_address: number;
    qvel_address: number;

    position_count: number;
    dof_count: number;

    axis: Vector3;
    position: Vector3;

    limited: boolean;
    position_range: [number, number] | null;

    default_position: number[];
}

export type ActuatorCapability =
    | "position"
    | "velocity"
    | "torque"
    | "general";

export type TransmissionType =
    | "joint"
    | "joint_in_parent"
    | "tendon"
    | "site"
    | "body"
    | "slider_crank"
    | "unknown";

export interface ActuatorInfo {
    id: number;
    name: string;

    transmission: TransmissionType;

    target_ids: number[];
    target_name: string | null;

    joint_id: number | null;
    joint_name: string | null;

    control_limited: boolean;
    control_range: [number, number] | null;

    force_limited: boolean;
    force_range: [number, number] | null;

    gear: number[];

    gain_type: number;
    bias_type: number;
    dynamics_type: number;

    gain_parameters: number[];
    bias_parameters: number[];
    dynamics_parameters: number[];

    capability: ActuatorCapability;
}

export interface BodyInfo {
    id: number;
    name: string;

    parent_id: number | null;
    parent_name: string | null;

    mass: number;
    inertia: Vector3;

    position: Vector3;
    orientation: Quaternion;

    joint_ids: number[];
    geometry_ids: number[];
}

export interface KeyframeInfo {
    id: number;
    name: string;
    time: number;

    qpos: number[];
    qvel: number[];
    control: number[];
    activation: number[];
}

export interface ModelMetadata {
    name: string;

    joints: JointInfo[];
    actuators: ActuatorInfo[];
    bodies: BodyInfo[];
    keyframes: KeyframeInfo[];
}


export interface RobotInfo {
    name: string;
    source: string;

    controllable_joint_names: string[];

    metadata: ModelMetadata;
}


export interface JointState {

    name: string;

    position: number | number[];

    velocity: number | number[];

    acceleration: number | number[];
}

export interface ActuatorState {
    name: string;
    control: number;
    force: number;
}

export interface BodyPose {
    name: string;
    position: Vector3;
    orientation: Quaternion;
}

export interface RobotState {
    time: number;

    joints: Record<string, JointState>;
    actuators: Record<string, ActuatorState>;
    bodies: Record<string, BodyPose>;

    contact_count: number;
}

export interface RobotStateResponse {
    name: string;
    source: string;
    received_at: number;

    state: RobotState;
}


export interface RobotStateMessage {

    type: "robot_states";

    source: string;

    timestamp: number;

    robots: Record<
        string,
        RobotStateResponse
    >;
}


export interface TelemetryMessage {

    type: "telemetry";

    timestamp: number;

    status: SimulationStatus;

    mode: SimulationMode;

    statistics: SimulationStatistics;
}
