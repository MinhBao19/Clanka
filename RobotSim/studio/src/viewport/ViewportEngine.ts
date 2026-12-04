import * as THREE from "three";
import { CartesianGizmo } from "./CartesianGizmo";
import { CartesianOverlay } from "./CartesianOverlay";
import type { CartesianWorkspaceState } from "../workspace/CartesianWorkspace";

import { api, websocketURL } from "../api/client";

import { decodeRenderingFrame } from "../api/protocol";

import { MeshAssetLoader } from "./assets";

import {
    createMaterial,
    createPrimitiveGeometry,
} from "./geometry";

import { CameraController } from "./CameraController";

import { SelectionController } from "./SelectionController";

import type {
    RenderingFrame,
    SceneInfo,
} from "../types/robotsim";

import type {
    CameraView,
    ViewportSettings,
} from "./settings";


interface ViewportCallbacks {
    onCartesianPatch: (name: string, patch: Partial<Omit<CartesianWorkspaceState, "robotName">>) => void;

    onFPS: (fps: number) => void;

    onConnection: (connected: boolean) => void;

    onMessage: (message: string) => void;

    onError: (message: string) => void;

    onSelect: (name: string | null) => void;
}


interface GeometryRecord {

    mesh: THREE.Mesh;

    collision: boolean;

    ground: boolean;
}


export class ViewportEngine {

    private readonly scene = new THREE.Scene();
    private readonly ghostRoot = new THREE.Group();
    private readonly ghostMaterial = new THREE.MeshBasicMaterial({color: 0x55cfff, transparent: true, opacity: 0.25, depthWrite: false});
    private readonly cartesianOverlay = new CartesianOverlay(this.scene);
    private cartesianFrame: RenderingFrame | null = null;
    private cartesianWorkspace: CartesianWorkspaceState | null = null;

    private readonly renderer: THREE.WebGLRenderer;

    private readonly cameraController: CameraController;
    private readonly cartesianGizmo: CartesianGizmo;

    private readonly selection: SelectionController;

    private readonly loader = new MeshAssetLoader();

    private readonly modelGroup = new THREE.Group();

    private readonly bodyGroups = new Map<number, THREE.Group>();

    private readonly records: GeometryRecord[] = [];

    private readonly primitives = new Set<THREE.BufferGeometry>();

    private readonly materials = new Set<THREE.Material>();

    private readonly axes = new THREE.AxesHelper(0.5);

    private readonly keyLight: THREE.DirectionalLight;

    private readonly observer: ResizeObserver;

    private grid: THREE.GridHelper | null = null;

    private socket: WebSocket | null = null;

    private latestFrame: RenderingFrame | null = null;

    private sceneRevision = "";

    private disposed = false;

    private initialised = false;

    private animationId = 0;

    private reconnectTimer = 0;

    private lastRender = 0;

    private lastFPSUpdate = performance.now();

    private frames = 0;

    private dirty = true;

    private running = false;

    private floorSize = 10;

    private pointerStart: THREE.Vector2 | null = null;

    private lastFrameStep: bigint | null = null;

    private lastFrameTime: number | null = null;

    private settings: ViewportSettings;


    constructor(

        private readonly container: HTMLElement,

        settings: ViewportSettings,

        private readonly callbacks: ViewportCallbacks,

    ) {

        this.settings = { ...settings };

        this.renderer = new THREE.WebGLRenderer({

            antialias: true,

            powerPreference: "high-performance",
        });

        this.renderer.setPixelRatio(

            Math.min(window.devicePixelRatio, 2),
        );

        this.renderer.outputColorSpace = THREE.SRGBColorSpace;

        this.renderer.toneMapping = THREE.ACESFilmicToneMapping;

        this.renderer.toneMappingExposure = 1;

        this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

        this.renderer.domElement.tabIndex = 0;

        container.appendChild(this.renderer.domElement);

        this.cameraController = new CameraController(

            this.renderer.domElement,
        );

        this.cartesianGizmo = new CartesianGizmo(this.scene, this.cameraController.camera,
            this.renderer.domElement, this.callbacks.onCartesianPatch,
            dragging => { this.cameraController.controls.enabled = !dragging; if (dragging) this.pointerStart = null; },
            () => this.invalidate());
        this.selection = new SelectionController(this.scene);

        const ambient = new THREE.HemisphereLight(

            0xe7efff,

            0x89939f,

            1.8,
        );

        ambient.position.set(0, 0, 1);

        this.scene.add(ambient);

        this.keyLight = new THREE.DirectionalLight(

            0xfff5e6,

            2.0,
        );

        this.keyLight.position.set(3, -4, 7);

        this.keyLight.castShadow = true;

        this.keyLight.shadow.mapSize.set(2048, 2048);

        this.keyLight.shadow.camera.left = -5;

        this.keyLight.shadow.camera.right = 5;

        this.keyLight.shadow.camera.top = 5;

        this.keyLight.shadow.camera.bottom = -5;

        this.keyLight.shadow.camera.near = 0.1;

        this.keyLight.shadow.camera.far = 25;

        this.keyLight.shadow.bias = -0.0002;

        this.keyLight.shadow.normalBias = 0.015;

        this.scene.add(this.keyLight);

        const fill = new THREE.DirectionalLight(

            0xb5d0ff,

            1.1,
        );

        fill.position.set(-4, 3, 4);

        this.scene.add(fill);

        this.axes.position.z = 0.006;

        this.scene.add(this.axes);

        this.modelGroup.visible = false;

        this.scene.add(this.modelGroup);
        this.scene.add(this.ghostRoot);

        this.observer = new ResizeObserver(this.resize);

        this.observer.observe(container);

        this.renderer.domElement.addEventListener(

            "pointerdown",

            this.onPointerDown,
        );

        this.renderer.domElement.addEventListener(

            "pointerup",

            this.onPointerUp,
        );

        this.renderer.domElement.addEventListener(

            "keydown",

            this.onKeyDown,
        );

        this.cameraController.controls.addEventListener(

            "change",

            this.invalidate,
        );

        this.setSettings(settings);

        this.resize();

        this.animationId = requestAnimationFrame(this.animate);
    }


    private invalidate = (): void => {

        this.dirty = true;
    };


    private resize = (): void => {

        const width = this.container.clientWidth;

        const height = this.container.clientHeight;

        if (!width || !height) return;

        this.renderer.setSize(width, height);

        this.cameraController.resize(width, height);

        this.invalidate();
    };


    private rebuildGrid(): void {

        if (this.grid) {

            this.grid.removeFromParent();

            this.grid.geometry.dispose();

            const materials = Array.isArray(this.grid.material)

                ? this.grid.material

                : [this.grid.material];

            for (const material of materials) {

                material.dispose();
            }
        }

        const spacing = Math.max(

            0.05,

            this.settings.gridSpacing,
        );

        const divisions = Math.min(

            200,

            Math.max(2, Math.round(this.floorSize / spacing)),
        );

        this.grid = new THREE.GridHelper(

            this.floorSize,

            divisions,

            0x758395,

            0x495665,
        );

        this.grid.rotateX(Math.PI / 2);

        this.grid.position.z = 0.003;

        this.grid.visible = this.settings.showGrid;

        this.scene.add(this.grid);
    }


    private getBodyGroup(id: number): THREE.Group {

        let group = this.bodyGroups.get(id);

        if (!group) {

            group = new THREE.Group();

            this.bodyGroups.set(id, group);

            this.modelGroup.add(group);
        }

        return group;
    }


    async initialise(sceneInfo: SceneInfo): Promise<void> {

        this.callbacks.onMessage("Retrieving scene metadata...");

        try {

            const [metadata, manifest] = await Promise.all([

                api.renderingMetadata(),

                api.assetManifest(),
            ]);

            if (this.disposed) return;

            if (

                metadata.scene_revision !== manifest.scene_revision

                || metadata.scene_revision !== sceneInfo.revision

            ) {

                throw new Error("Scene revision mismatch");
            }

            this.sceneRevision = metadata.scene_revision;

            const meshHashes = new Map(

                manifest.meshes.map(reference => [

                    reference.source_id,

                    reference.content_hash,
                ]),
            );

            const bodyEntities = new Map<string, string>();

            for (const entity of sceneInfo.entities) {

                if (

                    entity.type !== "robot"

                    && entity.type !== "object"

                ) continue;

                for (const bodyName of entity.body_names) {

                    bodyEntities.set(bodyName, entity.name);
                }
            }

            const visualBodies = new Set(

                metadata.geometries

                    .filter(info => info.group === 2)

                    .map(info => info.body_id),
            );

            const geometries = metadata.geometries;

            let loaded = 0;

            for (let start = 0; start < geometries.length; start += 8) {

                if (this.disposed) return;

                const batch = geometries.slice(start, start + 8);

                await Promise.all(batch.map(async info => {

                    const collision =

                        info.group === 3

                        || (

                            info.group === 0

                            && visualBodies.has(info.body_id)

                            && (

                                info.collision_type !== 0

                                || info.collision_affinity !== 0
                            )
                        );

                    const ground =

                        info.type === "plane"

                        && info.body_id === 0;

                    let geometry: THREE.BufferGeometry | null;

                    if (info.type === "mesh" && info.mesh_id !== null) {

                        const hash = meshHashes.get(info.mesh_id);

                        if (!hash) {

                            throw new Error(
                                `Missing mesh ${info.mesh_id}`,
                            );
                        }

                        geometry = await this.loader.load(hash);

                    } else {

                        geometry = createPrimitiveGeometry(info);

                        if (geometry) {

                            this.primitives.add(geometry);
                        }
                    }

                    if (this.disposed) {

                        if (geometry && info.type !== "mesh") {

                            geometry.dispose();
                        }

                        return;
                    }

                    if (geometry) {

                        const material = createMaterial(

                            info,

                            metadata.resolved_materials[String(info.id)],

                            collision,
                        );

                        this.materials.add(material);

                        if (ground) {

                            material.color.set(this.settings.groundColour);

                            material.roughness = 1;

                            material.metalness = 0;

                            this.floorSize = 2 * Math.max(

                                info.size[0],

                                info.size[1],

                                1,
                            );
                        }

                        const mesh = new THREE.Mesh(

                            geometry,

                            material,
                        );

                        mesh.name = info.name;

                        mesh.position.fromArray(info.position);

                        mesh.quaternion.fromArray(info.orientation);

                        mesh.castShadow = !collision && !ground;

                        mesh.receiveShadow = !collision;

                        this.getBodyGroup(info.body_id).add(mesh);

                        this.records.push({

                            mesh,

                            collision,

                            ground,
                        });

                        const entityName = bodyEntities.get(info.body_name);

                        if (entityName && !ground) {

                            this.selection.register(entityName, mesh);
                        }
                    }

                    loaded++;

                    this.callbacks.onMessage(

                        `Loading geometry ${loaded} / ${geometries.length}`,
                    );
                }));
            }

            if (this.disposed) return;

            this.rebuildGrid();

            this.applyVisualisation();

            this.connect();

        } catch (error) {

            if (!this.disposed) {

                this.callbacks.onError(String(error));

                this.callbacks.onMessage("");
            }
        }
    }


    private connect = (): void => {

        if (this.disposed) return;

        const socket = new WebSocket(

            websocketURL("/ws/v1/rendering?rate=60"),
        );

        this.socket = socket;

        socket.binaryType = "arraybuffer";

        socket.onopen = () => {

            if (this.disposed) return;

            this.callbacks.onConnection(true);

            this.callbacks.onMessage("Waiting for rendering frame...");
        };

        socket.onmessage = event => {

            if (this.disposed) return;

            try {

                const frame = decodeRenderingFrame(

                    event.data as ArrayBuffer,
                );

                if (frame.sceneRevision !== this.sceneRevision) {

                    this.callbacks.onError(

                        "Scene revision changed. Reload Studio.",
                    );

                    return;
                }

                this.latestFrame = frame;

            } catch (error) {

                this.callbacks.onError(String(error));
            }
        };

        socket.onerror = () => socket.close();

        socket.onclose = () => {

            if (this.disposed) return;

            this.cartesianFrame = null;
            this.ghostRoot.clear();
            this.cartesianOverlay.update(null, null);
            this.cartesianGizmo.update(null, null, this.cameraController.camera);
            this.invalidate();
            this.callbacks.onConnection(false);

            this.callbacks.onMessage(

                "Rendering disconnected. Reconnecting...",
            );

            this.reconnectTimer = window.setTimeout(

                this.connect,

                1500,
            );
        };
    };


    private updateGhost(workspace: CartesianWorkspaceState | null): void {
        this.ghostRoot.clear();
        if (!workspace?.active || !workspace.showGhost || !workspace.ghostPoses || !this.cartesianFrame) return;
        for (const [id, pose] of Object.entries(workspace.ghostPoses)) {
            const body = this.bodyGroups.get(Number(id));
            if (!body) continue;
            const group = new THREE.Group();
            group.position.fromArray(pose.position);
            group.quaternion.fromArray(pose.orientation).normalize();
            for (const record of this.records) {
                if (record.mesh.parent !== body || record.collision || record.ground) continue;
                const mesh = new THREE.Mesh(record.mesh.geometry, this.ghostMaterial);
                mesh.position.copy(record.mesh.position);
                mesh.quaternion.copy(record.mesh.quaternion);
                mesh.scale.copy(record.mesh.scale);
                group.add(mesh);
            }
            this.ghostRoot.add(group);
        }
    }

    setCartesianWorkspace(workspace: CartesianWorkspaceState | null): void {
        const previous = this.cartesianWorkspace;
        this.cartesianWorkspace = workspace;
        if (previous?.ghostPoses !== workspace?.ghostPoses || previous?.showGhost !== workspace?.showGhost || previous?.active !== workspace?.active) this.updateGhost(workspace);
        this.cartesianOverlay.update(workspace, this.cartesianFrame);
        this.cartesianGizmo.update(workspace, this.cartesianFrame, this.cameraController.camera);
        this.invalidate();
    }

    private applyFrame(frame: RenderingFrame): void {
        this.cartesianFrame = frame;
        this.cartesianOverlay.update(this.cartesianWorkspace, frame);
        this.cartesianGizmo.update(this.cartesianWorkspace, frame, this.cameraController.camera);

        const changed =

            this.lastFrameStep !== frame.stepCount

            || this.lastFrameTime !== frame.simulationTime;

        if (!changed && this.initialised && !this.running) {

            return;
        }

        this.lastFrameStep = frame.stepCount;

        this.lastFrameTime = frame.simulationTime;

        for (const [id, group] of this.bodyGroups) {

            if (id >= frame.bodyCount) continue;

            const i = id * 7;

            const values = frame.transforms;

            group.position.set(

                values[i],

                values[i + 1],

                values[i + 2],
            );

            group.quaternion.set(

                values[i + 3],

                values[i + 4],

                values[i + 5],

                values[i + 6],

            ).normalize();
        }

        this.modelGroup.visible = true;

        this.modelGroup.updateMatrixWorld(true);

        this.selection.update();

        if (!this.initialised) {

            this.initialised = true;

            this.frameWorkspace();

            this.callbacks.onMessage("");
        }

        this.invalidate();
    }


    private applyVisualisation(): void {

        const mode = this.settings.visualisation;

        for (const record of this.records) {

            const material = record.mesh.material as
                THREE.MeshStandardMaterial;

            if (record.ground) {

                record.mesh.visible = true;

                material.color.set(this.settings.groundColour);

                material.wireframe = false;

                continue;
            }

            if (record.collision) {

                record.mesh.visible =

                    mode === "collision"

                    || mode === "combined";

                material.wireframe = true;

            } else {

                record.mesh.visible = mode !== "collision";

                material.wireframe = mode === "wireframe";
            }
        }

        this.selection.update();

        this.invalidate();
    }


    setSettings(settings: ViewportSettings): void {

        const spacingChanged =

            settings.gridSpacing !== this.settings.gridSpacing;

        this.settings = { ...settings };

        this.scene.background = new THREE.Color(

            settings.background,
        );

        this.renderer.shadowMap.enabled = settings.shadows;

        this.keyLight.castShadow = settings.shadows;

        this.axes.visible = settings.showAxes;

        this.cameraController.setProjection(settings.projection);
        this.cartesianGizmo.update(this.cartesianWorkspace, this.cartesianFrame, this.cameraController.camera);

        if (!this.grid || spacingChanged) {

            this.rebuildGrid();
        }

        if (this.grid) {

            this.grid.visible = settings.showGrid;
        }

        this.applyVisualisation();

        this.invalidate();
    }


    setRunning(running: boolean): void {

        this.running = running;

        this.invalidate();
    }


    select(name: string | null): void {

        this.selection.select(name);

        this.invalidate();
    }


    setView(view: CameraView): void {

        this.cameraController.setView(view);

        this.invalidate();
    }


    frameWorkspace(): void {

        const bounds = this.selection.getWorkspaceBounds();

        this.cameraController.fitBounds(bounds);

        this.invalidate();
    }


    focusSelected(): void {

        const name = this.selection.selectedName;

        if (!name) return;

        this.cameraController.fitBounds(

            this.selection.getBounds(name),

            1.4,
        );

        this.invalidate();
    }


    private onPointerDown = (event: PointerEvent): void => {

        if (event.button !== 0) return;

        this.renderer.domElement.focus();

        this.pointerStart = new THREE.Vector2(

            event.clientX,

            event.clientY,
        );
    };


    private onPointerUp = (event: PointerEvent): void => {

        if (this.cartesianGizmo.consumeClick()) { this.pointerStart = null; return; }
        if (event.button !== 0 || !this.pointerStart) return;

        const distance = this.pointerStart.distanceTo(

            new THREE.Vector2(event.clientX, event.clientY),
        );

        this.pointerStart = null;

        // Distinguish clicking from camera dragging.

        if (distance > 5) return;

        const name = this.selection.pick(

            event.clientX,

            event.clientY,

            this.renderer.domElement,

            this.cameraController.camera,
        );

        this.select(name);

        this.callbacks.onSelect(name);
    };


    private onKeyDown = (event: KeyboardEvent): void => {

        switch (event.key.toLowerCase()) {

            case "f":

                this.focusSelected();

                break;

            case "home":

                this.frameWorkspace();

                break;

            case "1":

                this.setView("perspective");

                break;

            case "2":

                this.setView("top");

                break;

            case "3":

                this.setView("front");

                break;

            case "4":

                this.setView("side");

                break;

            case "escape":

                this.select(null);

                this.callbacks.onSelect(null);

                break;

            default:

                return;
        }

        event.preventDefault();
    };


    private animate = (now: number): void => {

        if (this.disposed) return;

        this.animationId = requestAnimationFrame(this.animate);

        if (this.latestFrame) {

            this.applyFrame(this.latestFrame);

            this.latestFrame = null;
        }

        this.cameraController.update();

        const minimumInterval = this.settings.fpsLimit

            ? 1000 / this.settings.fpsLimit

            : 0;

        const shouldRender =

            this.dirty

            || this.running

            || !this.settings.renderOnDemand;

        if (

            shouldRender

            && now - this.lastRender >= minimumInterval - 0.5

        ) {

            this.renderer.render(

                this.scene,

                this.cameraController.camera,
            );

            this.lastRender = now;

            this.dirty = false;

            this.frames++;
        }

        const elapsed = now - this.lastFPSUpdate;

        if (elapsed >= 1000) {

            this.callbacks.onFPS(

                Math.round(this.frames * 1000 / elapsed),
            );

            this.frames = 0;

            this.lastFPSUpdate = now;
        }
    };


    dispose(): void {

        this.disposed = true;

        cancelAnimationFrame(this.animationId);

        window.clearTimeout(this.reconnectTimer);

        this.socket?.close();

        this.observer.disconnect();

        this.renderer.domElement.removeEventListener(

            "pointerdown",

            this.onPointerDown,
        );

        this.renderer.domElement.removeEventListener(

            "pointerup",

            this.onPointerUp,
        );

        this.renderer.domElement.removeEventListener(

            "keydown",

            this.onKeyDown,
        );

        this.cartesianGizmo.dispose();
        this.cartesianOverlay.dispose();
        this.ghostRoot.clear();
        this.ghostRoot.removeFromParent();
        this.ghostMaterial.dispose();
        this.cameraController.dispose();

        this.selection.dispose();

        this.loader.dispose();

        for (const geometry of this.primitives) {

            geometry.dispose();
        }

        for (const material of this.materials) {

            material.dispose();
        }

        for (const helper of [this.grid, this.axes]) {

            if (!helper) continue;

            helper.geometry.dispose();

            const materials = Array.isArray(helper.material)

                ? helper.material

                : [helper.material];

            for (const material of materials) {

                material.dispose();
            }
        }

        this.keyLight.shadow.dispose();

        this.renderer.dispose();

        this.renderer.domElement.remove();

        this.scene.clear();
    }
}
