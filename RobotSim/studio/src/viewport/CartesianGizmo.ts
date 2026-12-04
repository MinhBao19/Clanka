import * as THREE from "three";
import { TransformControls } from "three/addons/controls/TransformControls.js";
import type { CartesianWorkspaceState } from "../workspace/CartesianWorkspace";
import type { Pose } from "../types/kinematics";
import type { RenderingFrame } from "../types/robotsim";
import { composePoses, relativePose, identityPose, isValidPose } from "../utils/cartesianMath";

export class CartesianGizmo {
    private readonly control: TransformControls;
    private readonly proxy = new THREE.Object3D();
    private workspace: CartesianWorkspaceState | null = null;
    private reference: Pose = identityPose();
    private initialTarget: Pose = identityPose();
    private initialRotation = new THREE.Quaternion();
    private owner: string | null = null;
    private dragging = false;
    private suppressClick = false;
    constructor(scene: THREE.Scene, camera: THREE.Camera, element: HTMLElement,
        private readonly onPatch: (name: string, patch: Partial<Omit<CartesianWorkspaceState, "robotName">>) => void,
        private readonly onDrag: (dragging: boolean) => void,
        private readonly invalidate: () => void) {
        this.control = new TransformControls(camera, element);
        this.control.setSize(0.85);
        scene.add(this.proxy, this.control.getHelper());
        this.control.enabled = false;
        this.control.addEventListener("change", this.invalidate);
        this.control.addEventListener("dragging-changed", this.dragChanged);
        this.control.addEventListener("objectChange", this.objectChanged);
    }
    private dragChanged = (): void => {
        if (this.control.dragging && this.workspace?.robotName) {
            this.owner = this.workspace.robotName;
            this.initialTarget = this.workspace.target;
            this.initialRotation.copy(this.proxy.quaternion);
            this.dragging = true;
            this.suppressClick = true;
            this.onDrag(true);
            this.onPatch(this.owner, {dragging: true});
        } else this.finish();
    };
    private finish(): void {
        if (!this.dragging) return;
        this.dragging = false;
        this.onDrag(false);
        if (this.owner) this.onPatch(this.owner, {dragging: false});
        this.owner = null;
    }
    private objectChanged = (): void => {
        if (!this.dragging || !this.owner) return;
        const original = composePoses(this.reference, this.initialTarget);
        const delta = this.proxy.quaternion.clone().multiply(this.initialRotation.clone().invert());
        const rotation = delta.multiply(new THREE.Quaternion().fromArray(original.orientation)).normalize();
        const world: Pose = {position: this.proxy.position.toArray(), orientation: rotation.toArray()};
        const target = relativePose(this.reference, world);
        if (isValidPose(target)) this.onPatch(this.owner, {target});
        this.invalidate();
    };
    consumeClick(): boolean {
        const blocked = this.dragging || this.suppressClick;
        this.suppressClick = false;
        return blocked;
    }
    beginPointer(): void { if (!this.dragging) this.suppressClick = false; }
    update(workspace: CartesianWorkspaceState | null, frame: RenderingFrame | null, camera: THREE.Camera): void {
        const previous = this.workspace;
        this.workspace = workspace;
        this.control.camera = camera;
        const valid = workspace?.active && workspace.targetReady && workspace.showGizmo && workspace.robotName && frame;
        let reference: Pose | null = null;
        if (valid && workspace && frame) {
            if (workspace.referenceBody === null) reference = identityPose();
            else {
                const id = workspace.referenceBodyId;
                if (id !== null && Number.isInteger(id) && id >= 0 && id < frame.bodyCount) {
                    const a = frame.transforms, i = id * 7;
                    reference = {position: [a[i],a[i+1],a[i+2]], orientation: [a[i+3],a[i+4],a[i+5],a[i+6]]};
                }
            }
        }
        if (!workspace || !reference || !isValidPose(reference) || !isValidPose(workspace.target)
            || (this.dragging && (previous?.robotName !== workspace.robotName || previous.bodyId !== workspace.bodyId || previous.referenceBodyId !== workspace.referenceBodyId))) {
            this.finish();
            this.control.detach();
            this.control.enabled = false;
            return;
        }
        if (this.dragging) return;
        this.reference = reference;
        const world = composePoses(reference, workspace.target);
        this.proxy.position.fromArray(world.position);
        this.proxy.quaternion.fromArray(workspace.gizmoSpace === "tool" ? world.orientation : reference.orientation).normalize();
        this.proxy.updateMatrixWorld(true);
        this.control.setMode(workspace.gizmoMode);
        this.control.setSpace("local");
        this.control.setTranslationSnap(workspace.translationSnap);
        this.control.setRotationSnap(workspace.rotationSnap);
        if (this.control.object !== this.proxy) this.control.attach(this.proxy);
        this.control.enabled = true;
    }
    dispose(): void {
        this.finish();
        this.control.detach();
        this.control.getHelper().removeFromParent();
        this.proxy.removeFromParent();
        this.control.dispose();
    }
}
