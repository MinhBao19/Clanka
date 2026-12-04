import type {

    AssetDescriptor,

    AssetManifest,

    RenderingMetadata,

    RobotInfo,

    RobotStateResponse,

    SceneInfo,

    SimulationInfo,

    SimulationMode,

} from "../types/robotsim";

import type {
    KinematicsCapabilities,
    ForwardKinematicsRequest,
    ForwardKinematicsResult,
    ForwardAllRequest,
    ForwardAllResult,
    JacobianRequest,
    JacobianResult,
    InverseKinematicsRequest,
    IKResult,
} from "../types/kinematics";


const PREFIX = "/api/v1";


export class APIError extends Error {

    readonly status: number;

    constructor(
        status: number,
        message: string,
    ) {

        super(message);

        this.name = "APIError";

        this.status = status;
    }
}


async function request<T>(

    path: string,

    options?: RequestInit,

): Promise<T> {

    const response = await fetch(

        `${PREFIX}${path}`,

        {

            ...options,

            headers: {

                "Content-Type": "application/json",

                ...options?.headers,
            },
        },
    );

    if (!response.ok) {

        let message = response.statusText;

        try {

            const error = await response.json();

            message = typeof error.detail === "string"

                ? error.detail

                : JSON.stringify(error.detail);

        } catch {

            // Preserve HTTP status text.
        }

        throw new APIError(

            response.status,

            message,
        );
    }

    return response.json() as Promise<T>;
}


function post<T>(

    path: string,

    body?: unknown,

): Promise<T> {

    return request<T>(

        path,

        {

            method: "POST",

            body: body === undefined

                ? undefined

                : JSON.stringify(body),
        },
    );
}


export const api = {

    health: () => request<{

        status: string;

        protocol_version: number;

    }>("/health"),


    simulation: () => request<SimulationInfo>(

        "/simulation",
    ),


    scene: () => request<SceneInfo>(

        "/scene",
    ),


    start: () => post<SimulationInfo>(

        "/simulation/start",
    ),


    pause: () => post<SimulationInfo>(

        "/simulation/pause",
    ),


    resume: () => post<SimulationInfo>(

        "/simulation/resume",
    ),


    stop: () => post<SimulationInfo>(

        "/simulation/stop",
    ),


    reset: () => post<SimulationInfo>(

        "/simulation/reset",
    ),


    step: (steps = 1) => post<SimulationInfo>(

        "/simulation/step",

        { steps },
    ),


    setMode: (mode: SimulationMode) =>

        post<SimulationInfo>(

            "/simulation/mode",

            { mode },
        ),


    setSpeed: (factor: number) =>

        post<SimulationInfo>(

            "/simulation/speed",

            { factor },
        ),


    renderingMetadata: () =>

        request<RenderingMetadata>(

            "/rendering/metadata",
        ),


    assetManifest: () =>

        request<AssetManifest>(

            "/rendering/manifest",
        ),


    assetDescriptor: (hash: string) =>

        request<AssetDescriptor>(

            `/rendering/assets/${hash}`,
        ),


    assetArray: async (

        hash: string,

        arrayName: string,

    ): Promise<ArrayBuffer> => {

        const response = await fetch(

            `${PREFIX}/rendering/assets/` +

            `${hash}/${arrayName}`,
        );

        if (!response.ok) {

            throw new APIError(

                response.status,

                `Asset retrieval failed: ${arrayName}`,
            );
        }

        return response.arrayBuffer();
    },


    robot: (name: string) =>

        request<RobotInfo>(

            `/robots/${encodeURIComponent(name)}`,
        ),


    robotState: (name: string) =>

        request<RobotStateResponse>(

            `/robots/${encodeURIComponent(name)}/state`,
        ),

    kinematicsCapabilities: (name: string) =>
        request<KinematicsCapabilities>(
            `/robots/${encodeURIComponent(name)}/kinematics`,
        ),

    forwardKinematics: (
        name: string,
        payload: ForwardKinematicsRequest,
    ) => post<ForwardKinematicsResult>(
        `/robots/${encodeURIComponent(name)}/kinematics/fk`,
        payload,
    ),

    forwardAllKinematics: (
        name: string,
        payload: ForwardAllRequest = {},
    ) => post<ForwardAllResult>(
        `/robots/${encodeURIComponent(name)}/kinematics/fk/all`,
        payload,
    ),

    jacobian: (
        name: string,
        payload: JacobianRequest,
    ) => post<JacobianResult>(
        `/robots/${encodeURIComponent(name)}/kinematics/jacobian`,
        payload,
    ),

    inverseKinematics: (
        name: string,
        payload: InverseKinematicsRequest,
    ) => post<IKResult>(
        `/robots/${encodeURIComponent(name)}/kinematics/ik`,
        payload,
    ),


    setJointPositions: (

        name: string,

        positions: Record<string, number>,

    ) => post<{ accepted: boolean }>(

        `/robots/${encodeURIComponent(name)}/joints`,

        { positions },
    ),


    hold: (name: string) =>

        post<{ accepted: boolean }>(

            `/robots/${encodeURIComponent(name)}/hold`,
        ),
};


export function websocketURL(

    path: string,

): string {

    const protocol =

        window.location.protocol === "https:"

            ? "wss:"

            : "ws:";

    return (

        `${protocol}//${window.location.host}${path}`
    );
}
