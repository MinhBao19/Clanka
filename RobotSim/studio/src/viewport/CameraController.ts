import * as THREE from "three";

import { OrbitControls } from
    "three/addons/controls/OrbitControls.js";

import type {

    CameraView,

    ProjectionMode,

} from "./settings";


export class CameraController {

    readonly perspective: THREE.PerspectiveCamera;

    readonly orthographic: THREE.OrthographicCamera;

    readonly controls: OrbitControls;

    private activeCamera:
        | THREE.PerspectiveCamera
        | THREE.OrthographicCamera;

    private aspect = 1;

    private orthographicHeight = 5;

    private projection: ProjectionMode = "perspective";


    constructor(element: HTMLElement) {

        this.perspective = new THREE.PerspectiveCamera(
            45,
            1,
            0.01,
            200,
        );

        this.orthographic = new THREE.OrthographicCamera(
            -2.5,
            2.5,
            2.5,
            -2.5,
            0.01,
            200,
        );

        this.perspective.up.set(0, 0, 1);

        this.orthographic.up.set(0, 0, 1);

        this.perspective.position.set(4, -5, 3.5);

        this.activeCamera = this.perspective;

        this.controls = new OrbitControls(
            this.activeCamera,
            element,
        );

        this.controls.target.set(0.5, 0, 0.6);

        this.controls.enableDamping = true;

        this.controls.dampingFactor = 0.1;

        this.controls.minDistance = 0.1;

        this.controls.maxDistance = 100;

        this.controls.minZoom = 0.05;

        this.controls.maxZoom = 100;

        this.controls.update();
    }


    get camera(): THREE.Camera {

        return this.activeCamera;
    }


    resize(width: number, height: number): void {

        if (width <= 0 || height <= 0) return;

        this.aspect = width / height;

        this.perspective.aspect = this.aspect;

        this.perspective.updateProjectionMatrix();

        this.updateOrthographicFrustum();
    }


    private updateOrthographicFrustum(): void {

        const halfHeight = this.orthographicHeight / 2;

        const halfWidth = halfHeight * this.aspect;

        this.orthographic.left = -halfWidth;

        this.orthographic.right = halfWidth;

        this.orthographic.top = halfHeight;

        this.orthographic.bottom = -halfHeight;

        this.orthographic.updateProjectionMatrix();
    }


    setProjection(mode: ProjectionMode): void {

        if (mode === this.projection) return;

        const previous = this.activeCamera;

        const target = this.controls.target;

        const distance = previous.position.distanceTo(target);

        if (mode === "orthographic") {

            this.orthographicHeight =

                2 * distance *

                Math.tan(
                    THREE.MathUtils.degToRad(
                        this.perspective.fov / 2,
                    ),
                );

            this.orthographic.zoom = 1;

            this.updateOrthographicFrustum();

            this.orthographic.position.copy(previous.position);

            this.orthographic.quaternion.copy(previous.quaternion);

            this.activeCamera = this.orthographic;

        } else {

            const height =

                this.orthographicHeight / this.orthographic.zoom;

            const newDistance = height / (

                2 * Math.tan(
                    THREE.MathUtils.degToRad(
                        this.perspective.fov / 2,
                    ),
                )
            );

            const direction = previous.position.clone()

                .sub(target)

                .normalize();

            this.perspective.position.copy(target)

                .addScaledVector(direction, newDistance);

            this.perspective.quaternion.copy(previous.quaternion);

            this.activeCamera = this.perspective;
        }

        this.projection = mode;

        this.controls.object = this.activeCamera;

        this.controls.update();
    }


    setView(view: CameraView): void {

        const target = this.controls.target.clone();

        const distance = Math.max(

            this.activeCamera.position.distanceTo(target),

            0.5,
        );

        const directions: Record<CameraView, THREE.Vector3> = {

            perspective: new THREE.Vector3(1, -1.3, 0.9),

            top: new THREE.Vector3(0, -0.0001, 1),

            front: new THREE.Vector3(1, 0, 0),

            side: new THREE.Vector3(0, -1, 0),
        };

        this.activeCamera.position.copy(target)

            .addScaledVector(

                directions[view].normalize(),

                distance,
            );

        this.controls.update();
    }


    fitBounds(
        bounds: THREE.Box3,
        padding = 1.25,
    ): void {

        if (bounds.isEmpty()) return;

        const sphere = bounds.getBoundingSphere(

            new THREE.Sphere(),
        );

        const radius = Math.max(sphere.radius, 0.05);

        const direction = this.activeCamera.position.clone()

            .sub(this.controls.target)

            .normalize();

        if (direction.lengthSq() < 0.0001) {

            direction.set(1, -1, 1).normalize();
        }

        const verticalFOV = THREE.MathUtils.degToRad(

            this.perspective.fov,
        );

        const horizontalFOV = 2 * Math.atan(

            Math.tan(verticalFOV / 2) * this.aspect,
        );

        const limitingFOV = Math.min(

            verticalFOV,

            horizontalFOV,
        );

        const distance =

            padding * radius / Math.sin(limitingFOV / 2);

        this.controls.target.copy(sphere.center);

        this.activeCamera.position.copy(sphere.center)

            .addScaledVector(direction, distance);

        this.orthographicHeight =

            2 * radius * padding / Math.min(1, this.aspect);

        this.orthographic.zoom = 1;

        this.updateOrthographicFrustum();

        this.controls.update();
    }


    update(): boolean {

        return this.controls.update();
    }


    dispose(): void {

        this.controls.dispose();
    }
}
