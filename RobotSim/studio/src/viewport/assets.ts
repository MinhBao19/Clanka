import * as THREE from "three";

import { api } from "../api/client";


export class MeshAssetLoader {

    private cache = new Map<

        string,

        Promise<THREE.BufferGeometry>
    >();

    private disposed = false;


    load(hash: string): Promise<THREE.BufferGeometry> {

        if (this.disposed) {

            return Promise.reject(

                new Error("Asset loader disposed"),
            );
        }

        const cached = this.cache.get(hash);

        if (cached) {

            return cached;
        }

        const pending = this.loadMesh(hash)

            .then(geometry => {

                if (this.disposed) {

                    geometry.dispose();

                    throw new Error("Asset loader disposed");
                }

                return geometry;
            })

            .catch(error => {

                this.cache.delete(hash);

                throw error;
            });

        this.cache.set(hash, pending);

        return pending;
    }


    private async loadMesh(

        hash: string,

    ): Promise<THREE.BufferGeometry> {

        const descriptor =

            await api.assetDescriptor(hash);

        if (descriptor.type !== "mesh") {

            throw new Error("Expected mesh asset");
        }

        const names = [

            "vertices",

            "faces",

            "normals",

            "normal_indices",

            "texcoords",

            "texcoord_indices",
        ];

        const buffers = await Promise.all(

            names.map(async name => {

                const array = descriptor.arrays[name];

                if (!array) {

                    throw new Error(

                        `Missing mesh array: ${name}`,
                    );
                }

                if (array.byte_count === 0) {

                    return new ArrayBuffer(0);
                }

                const buffer = await api.assetArray(

                    hash,

                    name,
                );

                if (

                    buffer.byteLength !== array.byte_count

                ) {

                    throw new Error(

                        `Invalid mesh array size: ${name}`,
                    );
                }

                return buffer;
            }),
        );

        const vertices = new Float32Array(buffers[0]);

        const faces = new Int32Array(buffers[1]);

        const normals = new Float32Array(buffers[2]);

        const normalIndices = new Int32Array(buffers[3]);

        const texcoords = new Float32Array(buffers[4]);

        const texcoordIndices = new Int32Array(buffers[5]);

        const positions = new Float32Array(

            faces.length * 3,
        );

        const expandedNormals = new Float32Array(

            faces.length * 3,
        );

        const expandedUVs = new Float32Array(

            faces.length * 2,
        );

        let validNormals =

            normals.length > 0

            && normalIndices.length === faces.length;

        let validUVs =

            texcoords.length > 0

            && texcoordIndices.length === faces.length;

        for (let i = 0; i < faces.length; i++) {

            const vertex = faces[i] * 3;

            if (

                vertex < 0

                || vertex + 2 >= vertices.length

            ) {

                throw new Error("Invalid mesh vertex index");
            }

            positions[i * 3] = vertices[vertex];

            positions[i * 3 + 1] = vertices[vertex + 1];

            positions[i * 3 + 2] = vertices[vertex + 2];

            if (validNormals) {

                const normal = normalIndices[i] * 3;

                if (

                    normal < 0

                    || normal + 2 >= normals.length

                ) {

                    validNormals = false;

                } else {

                    expandedNormals[i * 3] =

                        normals[normal];

                    expandedNormals[i * 3 + 1] =

                        normals[normal + 1];

                    expandedNormals[i * 3 + 2] =

                        normals[normal + 2];
                }
            }

            if (validUVs) {

                const uv = texcoordIndices[i] * 2;

                if (

                    uv < 0

                    || uv + 1 >= texcoords.length

                ) {

                    validUVs = false;

                } else {

                    expandedUVs[i * 2] =

                        texcoords[uv];

                    expandedUVs[i * 2 + 1] =

                        texcoords[uv + 1];
                }
            }
        }

        const geometry = new THREE.BufferGeometry();

        geometry.setAttribute(

            "position",

            new THREE.BufferAttribute(positions, 3),
        );

        if (validNormals) {

            geometry.setAttribute(

                "normal",

                new THREE.BufferAttribute(

                    expandedNormals,

                    3,
                ),
            );

        } else {

            geometry.computeVertexNormals();
        }

        if (validUVs) {

            geometry.setAttribute(

                "uv",

                new THREE.BufferAttribute(

                    expandedUVs,

                    2,
                ),
            );
        }

        geometry.computeBoundingBox();

        geometry.computeBoundingSphere();

        return geometry;
    }


    dispose(): void {

        this.disposed = true;

        for (const pending of this.cache.values()) {

            void pending

                .then(geometry => geometry.dispose())

                .catch(() => {});
        }

        this.cache.clear();
    }
}
