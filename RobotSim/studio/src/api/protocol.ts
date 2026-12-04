import type {

    RenderingFrame,

} from "../types/robotsim";


export const HEADER_SIZE = 44;

export const TRANSFORM_WIDTH = 7;

export const TRANSFORM_BYTES = 28;

export const PROTOCOL_VERSION = 1;


export function decodeRenderingFrame(

    buffer: ArrayBuffer,

): RenderingFrame {

    if (buffer.byteLength < HEADER_SIZE) {

        throw new Error("Incomplete rendering frame");
    }

    const view = new DataView(buffer);

    const magic = String.fromCharCode(

        view.getUint8(0),

        view.getUint8(1),

        view.getUint8(2),

        view.getUint8(3),
    );

    if (magic !== "RSIM") {

        throw new Error("Invalid protocol identifier");
    }

    const version = view.getUint16(4, true);

    if (version !== PROTOCOL_VERSION) {

        throw new Error(

            `Unsupported protocol version: ${version}`,
        );
    }

    const messageType = view.getUint16(6, true);

    if (messageType !== 1) {

        throw new Error("Invalid message type");
    }

    const revisionBytes = new Uint8Array(

        buffer,

        8,

        16,
    );

    const sceneRevision = Array.from(

        revisionBytes,

        byte => byte.toString(16).padStart(2, "0"),

    ).join("");

    const stepCount = view.getBigUint64(

        24,

        true,
    );

    const simulationTime = view.getFloat64(

        32,

        true,
    );

    const bodyCount = view.getUint32(

        40,

        true,
    );

    const expectedSize =

        HEADER_SIZE + bodyCount * TRANSFORM_BYTES;

    if (buffer.byteLength !== expectedSize) {

        throw new Error("Invalid rendering payload size");
    }

    if (

        !Number.isFinite(simulationTime)

        || simulationTime < 0

    ) {

        throw new Error("Invalid simulation time");
    }

    const transforms = new Float32Array(

        buffer,

        HEADER_SIZE,

        bodyCount * TRANSFORM_WIDTH,
    );

    for (const value of transforms) {

        if (!Number.isFinite(value)) {

            throw new Error("Invalid body transformation");
        }
    }

    return {

        sceneRevision,

        stepCount,

        simulationTime,

        bodyCount,

        transforms,
    };
}
