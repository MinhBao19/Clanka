import * as THREE from "three";
import type { CartesianWorkspaceState } from "../workspace/CartesianWorkspace";
import type { RenderingFrame } from "../types/robotsim";
import type { Pose } from "../types/kinematics";
import { composePoses, identityPose, isValidPose } from "../utils/cartesianMath";

function bodyPose(frame: RenderingFrame, id: number | null): Pose | null {
    if (id === null || !Number.isInteger(id) || id < 0 || id >= frame.bodyCount) return null;
    const i = id * 7;
    const a = frame.transforms;
    const pose: Pose = {
        position: [a[i], a[i+1], a[i+2]],
        orientation: [a[i+3], a[i+4], a[i+5], a[i+6]],
    };
    return isValidPose(pose) ? pose : null;
}

function place(object: THREE.Object3D, pose: Pose): void {
    object.position.fromArray(pose.position);
    object.quaternion.fromArray(pose.orientation).normalize();
}

export class CartesianOverlay {
    private readonly root = new THREE.Group();
    private readonly current = new THREE.AxesHelper(0.14);
    private readonly target = new THREE.AxesHelper(0.19);
    private readonly reference = new THREE.AxesHelper(0.09);
    private readonly centre = new THREE.Mesh(
        new THREE.SphereGeometry(0.012, 16, 12),
        new THREE.MeshBasicMaterial({color: 0xffd54a, depthTest: false, depthWrite: false, toneMapped: false}),
    );
    private readonly line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
        new THREE.LineDashedMaterial({color: 0xffd54a, dashSize: 0.015, gapSize: 0.009, depthTest: false, depthWrite: false, toneMapped: false}),
    );

    constructor(scene: THREE.Scene) {
        for (const axes of [this.current, this.target, this.reference]) {
            const materials = Array.isArray(axes.material) ? axes.material : [axes.material];
            for (const material of materials) {
                material.depthTest = false;
                material.depthWrite = false;
                material.toneMapped = false;
            }
            axes.renderOrder = 30;
        }
        this.centre.renderOrder = 31;
        this.line.renderOrder = 29;
        this.line.frustumCulled = false;
        this.target.add(this.centre);
        this.root.add(this.current, this.target, this.reference, this.line);
        this.root.visible = false;
        scene.add(this.root);
    }

    update(workspace: CartesianWorkspaceState | null, frame: RenderingFrame | null): void {
        this.root.visible = false;
        if (!workspace?.active || !workspace.targetReady || !frame) return;
        const body = bodyPose(frame, workspace.bodyId);
        const reference = workspace.referenceBody === null
            ? identityPose() : bodyPose(frame, workspace.referenceBodyId);
        if (!body || !reference || !isValidPose(workspace.tool) || !isValidPose(workspace.target)) return;
        const current = composePoses(body, workspace.tool);
        const target = composePoses(reference, workspace.target);
        if (!isValidPose(current) || !isValidPose(target)) return;
        place(this.current, current);
        place(this.target, target);
        place(this.reference, reference);
        this.current.visible = workspace.showCurrentPose;
        this.target.visible = workspace.showTargetPose;
        this.reference.visible = workspace.showCurrentPose || workspace.showTargetPose;
        this.line.visible = workspace.showCurrentPose && workspace.showTargetPose
            && this.current.position.distanceToSquared(this.target.position) > 1e-12;
        if (this.line.visible) {
            const positions = this.line.geometry.getAttribute("position");
            positions.setXYZ(0, ...current.position);
            positions.setXYZ(1, ...target.position);
            positions.needsUpdate = true;
            this.line.computeLineDistances();
        }
        this.root.visible = true;
    }

    dispose(): void {
        this.root.removeFromParent();
        for (const object of [this.current, this.target, this.reference, this.centre, this.line]) {
            object.geometry.dispose();
            for (const material of Array.isArray(object.material) ? object.material : [object.material]) material.dispose();
        }
        this.root.clear();
    }
}
