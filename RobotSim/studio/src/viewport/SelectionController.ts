import * as THREE from "three";


export class SelectionController {

    private readonly raycaster = new THREE.Raycaster();

    private readonly pointer = new THREE.Vector2();

    private readonly entities = new Map<
        string,
        Set<THREE.Mesh>
    >();

    private readonly selectableMeshes: THREE.Mesh[] = [];

    private readonly selectionBounds = new THREE.Box3();

    private readonly selectionHelper: THREE.Box3Helper;

    private selected: string | null = null;


    constructor(scene: THREE.Scene) {

        this.selectionHelper = new THREE.Box3Helper(

            this.selectionBounds,

            new THREE.Color("#54a7fa"),
        );

        this.selectionHelper.visible = false;

        this.selectionHelper.renderOrder = 10;

        const material = this.selectionHelper.material;

        if (!Array.isArray(material)) {

            material.depthTest = false;

            material.transparent = true;

            material.opacity = 0.85;
        }

        scene.add(this.selectionHelper);
    }


    register(
        entityName: string,
        mesh: THREE.Mesh,
    ): void {

        let meshes = this.entities.get(entityName);

        if (!meshes) {

            meshes = new Set();

            this.entities.set(entityName, meshes);
        }

        meshes.add(mesh);

        mesh.userData.entityName = entityName;

        this.selectableMeshes.push(mesh);
    }


    pick(
        clientX: number,
        clientY: number,
        element: HTMLElement,
        camera: THREE.Camera,
    ): string | null {

        const rect = element.getBoundingClientRect();

        if (!rect.width || !rect.height) return null;

        this.pointer.set(

            ((clientX - rect.left) / rect.width) * 2 - 1,

            -((clientY - rect.top) / rect.height) * 2 + 1,
        );

        this.raycaster.setFromCamera(

            this.pointer,

            camera,
        );

        const visibleMeshes = this.selectableMeshes.filter(

            mesh => mesh.visible,
        );

        const intersections = this.raycaster.intersectObjects(

            visibleMeshes,

            false,
        );

        for (const intersection of intersections) {

            const name = intersection.object.userData.entityName;

            if (typeof name === "string") {

                return name;
            }
        }

        return null;
    }


    select(name: string | null): void {

        this.selected = name;

        this.update();
    }


    get selectedName(): string | null {

        return this.selected;
    }


    getBounds(name: string): THREE.Box3 {

        const bounds = new THREE.Box3();

        const meshes = this.entities.get(name);

        if (!meshes) return bounds;

        for (const mesh of meshes) {

            if (!mesh.visible) continue;

            mesh.updateWorldMatrix(true, false);

            if (!mesh.geometry.boundingBox) {

                mesh.geometry.computeBoundingBox();
            }

            const localBounds = mesh.geometry.boundingBox;

            if (localBounds) {

                bounds.union(

                    localBounds.clone().applyMatrix4(
                        mesh.matrixWorld,
                    ),
                );
            }
        }

        return bounds;
    }


    getWorkspaceBounds(): THREE.Box3 {

        const bounds = new THREE.Box3();

        for (const name of this.entities.keys()) {

            bounds.union(this.getBounds(name));
        }

        return bounds;
    }


    update(): void {

        if (!this.selected) {

            this.selectionHelper.visible = false;

            return;
        }

        const bounds = this.getBounds(this.selected);

        if (bounds.isEmpty()) {

            this.selectionHelper.visible = false;

            return;
        }

        this.selectionBounds.copy(bounds);

        this.selectionBounds.expandByScalar(0.015);

        this.selectionHelper.visible = true;

        this.selectionHelper.updateMatrixWorld(true);
    }


    dispose(): void {

        this.selectionHelper.removeFromParent();

        this.selectionHelper.geometry.dispose();

        const materials = Array.isArray(
            this.selectionHelper.material,
        )

            ? this.selectionHelper.material

            : [this.selectionHelper.material];

        for (const material of materials) {

            material.dispose();
        }

        this.entities.clear();

        this.selectableMeshes.length = 0;
    }
}
