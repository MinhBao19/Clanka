import * as THREE from "three";

import type {

    GeometryInfo,

    ResolvedMaterial,

} from "../types/robotsim";


export function createPrimitiveGeometry(

    info: GeometryInfo,

): THREE.BufferGeometry | null {

    const [x, y, z] = info.size;

    switch (info.type) {

        case "plane":

            return new THREE.PlaneGeometry(

                x > 0 ? x * 2 : 20,

                y > 0 ? y * 2 : 20,
            );


        case "box":

            return new THREE.BoxGeometry(

                x * 2,

                y * 2,

                z * 2,
            );


        case "sphere":

            return new THREE.SphereGeometry(

                x,

                32,

                24,
            );


        case "ellipsoid":

            return new THREE.SphereGeometry(

                1,

                32,

                24,

            ).scale(x, y, z);


        case "cylinder":

            return new THREE.CylinderGeometry(

                x,

                x,

                y * 2,

                32,

            ).rotateX(Math.PI / 2);


        case "capsule":

            return new THREE.CapsuleGeometry(

                x,

                y * 2,

                12,

                24,

            ).rotateX(Math.PI / 2);


        default:

            return null;
    }
}


export function createMaterial(

    geometry: GeometryInfo,

    resolved?: ResolvedMaterial,

    collision = false,

): THREE.MeshStandardMaterial {

    const rgba = resolved?.rgba ?? geometry.rgba;

    const [r, g, b, a] = rgba;

    const colour = new THREE.Color()

        .setRGB(r, g, b, THREE.SRGBColorSpace);

    return new THREE.MeshStandardMaterial({

        color: collision

            ? new THREE.Color("#39bde5")

            : colour,

        metalness: collision

            ? 0

            : resolved?.metallic ?? 0,

        roughness: collision

            ? 1

            : resolved?.roughness ?? 0.7,

        emissive: collision

            ? new THREE.Color("#000000")

            : colour,

        emissiveIntensity: collision

            ? 0

            : resolved?.emission ?? 0,

        opacity: collision ? 0.35 : a,

        transparent: collision || a < 1,

        depthWrite: !collision && a >= 1,

        wireframe: collision,

        side: THREE.DoubleSide,
    });
}
