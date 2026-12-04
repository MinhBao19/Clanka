import { api } from "../api/client";
import {
    useEffect,
    useMemo,
    useRef,
    useState,
} from "react";

import type {
    RobotInfo,
    RobotState,
    Vector3,
} from "../types/robotsim";

import type {
    Pose,
    IKMode,
    IKOptions,
    JacobianResult,
    KinematicsCapabilities,
} from "../types/kinematics";

import type {
    JointTargets,
} from "../control/JointCommandQueue";

import {
    CartesianController,
    configurationKey,
    getCurrentCartesianPose,
    getSolutionInvalidReason,
} from "../control/CartesianController";

import type {
    CartesianConfiguration,
    CartesianSolution,
} from "../control/CartesianController";

import {
    identityPose,
    clonePose,
    translatePose,
    rotatePose,
    DEG_TO_RAD,
} from "../utils/cartesianMath";

import CartesianPoseEditor, {
    CartesianNumericField,
} from "./CartesianPoseEditor";

import {
    useCartesianWorkspace,
    useCartesianTarget,
} from "../workspace/CartesianWorkspace";

import IKSolverSettings from "./IKSolverSettings";
import IKSolution from "./IKSolution";
import JacobianDiagnostics from "./JacobianDiagnostics";

interface Props {
    robot: RobotInfo;
    state: RobotState | null | undefined;
    locked: ReadonlySet<string>;
    commandBusy: boolean;
    connected: boolean;
    active?: boolean;
    onApply: (targets: JointTargets) => void;
}

const MODES: {
    value: IKMode;
    label: string;
}[] = [
    { value: "position", label: "Position" },
    { value: "orientation", label: "Rotation" },
    { value: "pose", label: "Pose" },
];

function errorMessage(error: unknown): string {
    return error instanceof Error
        ? error.message
        : String(error);
}

function defaultTargetBody(
    robot: RobotInfo,
    capabilities: KinematicsCapabilities,
): string {
    if (capabilities.body_names.includes("hand")) {
        return "hand";
    }

    const joints = capabilities.default_ik_joint_names;

    const lastJoint = robot.metadata.joints.find(
        joint => joint.name === joints.at(-1),
    );

    if (
        lastJoint
        && capabilities.body_names.includes(
            lastJoint.body_name,
        )
    ) {
        return lastJoint.body_name;
    }

    return capabilities.body_names.at(-1) ?? "";
}

function defaultReferenceBody(
    robot: RobotInfo,
    capabilities: KinematicsCapabilities,
): string | null {
    return robot.metadata.bodies.find(
        body =>
            body.parent_name === null
            && capabilities.body_names.includes(body.name),
    )?.name ?? null;
}

export default function CartesianControl({
    robot,
    state,
    locked,
    commandBusy,
    connected,
    active = true,
    onApply,
}: Props) {
    const controller = useMemo(
        () => new CartesianController(robot.name),
        [robot.name],
    );

    const [capabilities, setCapabilities] =
        useState<KinematicsCapabilities | null>(null);

    const [body, setBody] = useState("");

    const [referenceBody, setReferenceBody] =
        useState<string | null>(null);

    const {
        workspace,
        activate: activateWorkspace,
        deactivate: deactivateWorkspace,
        update: updateWorkspace,
    } = useCartesianWorkspace();

    const [target, setTarget] =
        useCartesianTarget(robot.name);

    const ownsWorkspace =
        workspace.robotName === robot.name;

    const [tool, setTool] =
        useState<Pose>(identityPose);

    const [selectedJoints, setSelectedJoints] =
        useState<string[]>([]);

    const [options, setOptions] =
        useState<IKOptions | null>(null);

    const [solution, setSolution] =
        useState<CartesianSolution | null>(null);

    const [jacobian, setJacobian] =
        useState<JacobianResult | null>(null);

    const [loading, setLoading] = useState(true);
    const [solving, setSolving] = useState(false);
    const [calculatingJacobian, setCalculatingJacobian] =
        useState(false);

    const [error, setError] =
        useState<string | null>(null);

    const [notice, setNotice] =
        useState<string | null>(null);

    const [translationStep, setTranslationStep] =
        useState(0.01);

    const [rotationStep, setRotationStep] =
        useState(5);

    const [movementFrame, setMovementFrame] =
        useState<"reference" | "tool">("reference");

    const mounted = useRef(true);

    useEffect(() => {
        if (!active) {
            return;
        }

        activateWorkspace(robot.name);

        return () => {
            deactivateWorkspace(robot.name);
        };
    }, [
        active,
        robot.name,
        activateWorkspace,
        deactivateWorkspace,
    ]);

    const latestState = useRef(state);
    latestState.current = state;

    const latestLocked = useRef(locked);
    latestLocked.current = locked;

    useEffect(() => {
        mounted.current = true;

        return () => {
            mounted.current = false;
        };
    }, []);

    useEffect(() => {
        if (!active || capabilities) return;

        let cancelled = false;

        setLoading(true);
        setError(null);

        controller.capabilities()
            .then(result => {
                if (cancelled) return;

                setCapabilities(result);

                setBody(
                    defaultTargetBody(robot, result),
                );

                setReferenceBody(
                    defaultReferenceBody(robot, result) === defaultTargetBody(robot, result)
                        ? null
                        : defaultReferenceBody(robot, result),
                );

                setSelectedJoints(
                    result.default_ik_joint_names,
                );

                setOptions(
                    result.inverse_kinematics.default_options,
                );

                updateWorkspace(robot.name, { targetReady: false });
            })
            .catch(error => {
                if (!cancelled) {
                    setError(errorMessage(error));
                }
            })
            .finally(() => {
                if (!cancelled) setLoading(false);
            });

        return () => {
            cancelled = true;
        };
    }, [active, capabilities, controller, robot, updateWorkspace]);

    const currentPose = useMemo(
        () => getCurrentCartesianPose(
            state,
            body,
            referenceBody,
            tool,
        ),
        [state, body, referenceBody, tool],
    );

    useEffect(() => {
        if (
            !active
            || !ownsWorkspace
            || !currentPose
            || !capabilities
        ) {
            return;
        }

        if (!workspace.targetReady) {
            setTarget(clonePose(currentPose));

            updateWorkspace(robot.name, {
                targetReady: true,
            });
        }
    }, [
        active,
        ownsWorkspace,
        workspace.targetReady,
        currentPose,
        capabilities,
        robot.name,
        setTarget,
        updateWorkspace,
    ]);

    useEffect(() => {
        if (!active || !ownsWorkspace) {
            return;
        }

        updateWorkspace(robot.name, {
            body,
            bodyId: robot.metadata.bodies.find(item => item.name === body)?.id ?? null,
            referenceBodyId: robot.metadata.bodies.find(item => item.name === referenceBody)?.id ?? null,
            referenceBody,
            tool,
            gizmoSpace: movementFrame,
        });
    }, [
        active,
        ownsWorkspace,
        robot.name,
        body,
        referenceBody,
        tool,
        movementFrame,
        updateWorkspace,
    ]);

    const effectiveJoints = useMemo(
        () => selectedJoints.filter(
            name => !locked.has(name),
        ),
        [selectedJoints, locked],
    );

    const configuration =
        useMemo<CartesianConfiguration | null>(
            () => options ? {
                body,
                referenceBody,
                tool,
                target,
                jointNames: effectiveJoints,
                options,
            } : null,
            [
                body,
                referenceBody,
                tool,
                target,
                effectiveJoints,
                options,
            ],
        );

    const key = configuration
        ? configurationKey(configuration)
        : "";

    const latestConfiguration = useRef(configuration);
    latestConfiguration.current = configuration;

    const latestKey = useRef(key);
    latestKey.current = key;

    const requestBusy = useRef(false);
    const generation = useRef(0);
    const lastRequest = useRef(0);
    const lastCompleted = useRef(-1);
    const latest = useRef({active, ownsWorkspace, connected, commandBusy, workspace, configuration, state, onApply});
    latest.current = {active, ownsWorkspace, connected, commandBusy, workspace, configuration, state, onApply};
    useEffect(() => {
        generation.current++;
        setSolution(null);
        updateWorkspace(robot.name, {ghostPoses: null});
    }, [key, active, ownsWorkspace, connected, workspace.interactionMode, robot.name, updateWorkspace]);

    useEffect(() => {
        if (!active || !ownsWorkspace || !connected || workspace.interactionMode === "manual") return;
        const timer = window.setInterval(() => {
            const x = latest.current;
            if (!x.active || !x.connected || !x.ownsWorkspace || !x.workspace.targetReady || x.commandBusy || !x.state || !x.configuration || requestBusy.current || lastCompleted.current === generation.current) return;
            if (performance.now() - lastRequest.current < 100) return;
            void runSolve(true);
        }, 50);
        return () => window.clearInterval(timer);
    }, [active, ownsWorkspace, connected, workspace.interactionMode]);

    useEffect(() => {
        setNotice(null);
        setJacobian(null);
    }, [key]);

    const invalidReason =
        !active || !ownsWorkspace || !workspace.targetReady
            ? "Cartesian target is not ready."
            : workspace.dragging
            ? "Finish manipulating the Cartesian target first."
            : configuration
                ? getSolutionInvalidReason(
                    solution,
                    configuration,
                    state,
                    locked,
                )
                : "Cartesian configuration unavailable.";

    function copyCurrentPose() {
        if (!currentPose) return;

        setTarget(clonePose(currentPose));
        setError(null);
    }

    function changeBody(next: string) {
        const nextReference =
            next === referenceBody
                ? null
                : referenceBody;

        setBody(next);
        setReferenceBody(nextReference);

        const pose = getCurrentCartesianPose(
            state,
            next,
            nextReference,
            tool,
        );

        if (pose) {
            setTarget(clonePose(pose));
            updateWorkspace(robot.name, { targetReady: true });
        } else {
            updateWorkspace(robot.name, { targetReady: false });
        }
    }

    function changeReference(next: string | null) {
        setReferenceBody(next);

        const pose = getCurrentCartesianPose(
            state,
            body,
            next,
            tool,
        );

        if (pose) {
            setTarget(clonePose(pose));
            updateWorkspace(robot.name, { targetReady: true });
        } else {
            updateWorkspace(robot.name, { targetReady: false });
        }
    }

    function toggleJoint(name: string) {
        setSelectedJoints(previous =>
            previous.includes(name)
                ? previous.filter(joint => joint !== name)
                : [...previous, name],
        );
    }

    function jog(
        axis: number,
        direction: number,
        rotation: boolean,
    ) {
        const delta: Vector3 = [0, 0, 0];

        delta[axis] = direction * (
            rotation
                ? rotationStep * DEG_TO_RAD
                : translationStep
        );

        setTarget(previous =>
            rotation
                ? rotatePose(
                    previous,
                    delta,
                    movementFrame,
                )
                : translatePose(
                    previous,
                    delta,
                    movementFrame,
                ),
        );
    }

    async function solve() { await runSolve(false); }

    async function runSolve(automatic: boolean) {
        const x = latest.current;
        const configuration = x.configuration;
        const state = x.state;
        const requestedGeneration = generation.current;
        const mode = x.workspace.interactionMode;
        const valid = () => mounted.current && generation.current === requestedGeneration && latest.current.active && latest.current.connected && latest.current.ownsWorkspace && latest.current.workspace.interactionMode === mode;
        if (requestBusy.current || !x.connected || !x.active || !x.ownsWorkspace || !x.workspace.targetReady || !configuration || !state || x.commandBusy || (!automatic && x.workspace.dragging)) return;
        requestBusy.current = true;
        lastRequest.current = performance.now();
        setSolving(true);
        setError(null);
        try {
            const result = await controller.solve(configuration, state);
            if (!valid() || result.configurationKey !== latestKey.current) return;
            setSolution(result);
            lastCompleted.current = requestedGeneration;
            if (result.result.success && automatic && mode === "live") {
                const now = latest.current;
                const reason = getSolutionInvalidReason(result, configuration, now.state, latestLocked.current);
                if (!reason && !now.commandBusy) now.onApply(result.result.joint_positions);
                else setNotice(reason ?? "Command queue busy; target not applied.");
            }
            if (result.result.success) {
                const fk = await api.forwardAllKinematics(robot.name, {joint_positions: result.result.joint_positions, reference_body: null});
                if (!valid()) return;
                const poses: Record<number, Pose> = {};
                for (const b of robot.metadata.bodies) if (fk.poses[b.name]) poses[b.id] = fk.poses[b.name];
                updateWorkspace(robot.name, {ghostPoses: poses});
            }
        } catch (error) {
            if (valid()) { setError(errorMessage(error)); lastCompleted.current = requestedGeneration; }
        } finally {
            requestBusy.current = false;
            if (mounted.current) setSolving(false);
        }
    }

    async function refreshJacobian() {
        if (!configuration || calculatingJacobian) {
            return;
        }

        const requestedKey = key;

        setCalculatingJacobian(true);
        setError(null);

        try {
            const result = await controller.jacobian(
                configuration,
            );

            if (
                mounted.current
                && requestedKey === latestKey.current
            ) {
                setJacobian(result);
            }
        } catch (error) {
            if (mounted.current) {
                setError(errorMessage(error));
            }
        } finally {
            if (mounted.current) {
                setCalculatingJacobian(false);
            }
        }
    }

    function applySolution() {
        const currentConfiguration =
            latestConfiguration.current;

        if (
            !active
            || !ownsWorkspace
            || !workspace.targetReady
            || workspace.dragging
            || !connected
            || !solution
            || !currentConfiguration
            || commandBusy
            || solving
        ) {
            return;
        }

        const reason = getSolutionInvalidReason(
            solution,
            currentConfiguration,
            latestState.current,
            latestLocked.current,
        );

        if (reason) {
            setError(reason);
            return;
        }

        try {
            onApply(solution.result.joint_positions);

            setNotice(
                "Joint targets submitted to command queue.",
            );

            setSolution(null);
            setError(null);
        } catch (error) {
            setError(errorMessage(error));
        }
    }

    if (loading) {
        return (
            <div className="cartesian-control">
                <div className="cartesian-muted">
                    Loading kinematics capabilities...
                </div>
            </div>
        );
    }

    if (!capabilities || !options || !configuration) {
        return (
            <div className="cartesian-control">
                <div className="cartesian-warning">
                    {error ?? "Kinematics unavailable."}
                </div>
            </div>
        );
    }

    const disabled = (solving && workspace.interactionMode === "manual") || commandBusy
        || !active || !ownsWorkspace || !workspace.targetReady
        || workspace.dragging;

    return (
        <div className="cartesian-control">
            <div className="cartesian-heading">
                Cartesian control
            </div>

            <label className="cartesian-setting-row"><span>Interaction</span>
                <select value={workspace.interactionMode} onChange={event => {
                    const mode = event.target.value;
                    if (mode === "live" && !window.confirm("Enable automatic simulated joint commands? No collision checking is performed.")) return;
                    updateWorkspace(robot.name, {interactionMode: mode === "live" ? "live" : mode === "preview" ? "preview" : "manual", ghostPoses: null});
                }}><option value="manual">Manual</option><option value="preview">Preview</option><option value="live">Live (simulation)</option></select>
            </label>
            <div className="cartesian-muted">{workspace.interactionMode === "live" ? "LIVE: target edits can move the simulated robot." : "No automatic actuation."}</div>
            <label className="cartesian-joint-option"><input type="checkbox" checked={workspace.showGhost} onChange={event => updateWorkspace(robot.name, {showGhost: event.target.checked})}/> Predicted robot</label>
            <label className="cartesian-setting-row">
                <span>Target body</span>

                <select
                    value={body}
                    disabled={disabled}
                    onChange={event =>
                        changeBody(event.target.value)
                    }
                >
                    {capabilities.body_names.map(name => (
                        <option key={name} value={name}>
                            {name}
                        </option>
                    ))}
                </select>
            </label>

            <label className="cartesian-setting-row">
                <span>Reference</span>

                <select
                    value={referenceBody ?? ""}
                    disabled={disabled}
                    onChange={event =>
                        changeReference(
                            event.target.value || null,
                        )
                    }
                >
                    <option value="">World</option>

                    {capabilities.body_names
                        .filter(name => name !== body)
                        .map(name => (
                            <option key={name} value={name}>
                                {name}
                            </option>
                        ))}
                </select>
            </label>

            <div className="cartesian-segmented">
                {MODES.filter(mode =>
                    capabilities.inverse_kinematics.modes
                        .includes(mode.value),
                ).map(mode => (
                    <button
                        key={mode.value}
                        disabled={disabled}
                        className={
                            options.mode === mode.value
                                ? "active"
                                : ""
                        }
                        onClick={() => setOptions({
                            ...options,
                            mode: mode.value,
                        })}
                    >
                        {mode.label}
                    </button>
                ))}
            </div>

            <CartesianPoseEditor
                value={target}
                current={currentPose}
                mode={options.mode}
                disabled={disabled}
                onChange={setTarget}
            />

            <button
                className="cartesian-secondary-button"
                disabled={!currentPose || disabled}
                onClick={copyCurrentPose}
            >
                Copy current pose to target
            </button>

            <details className="cartesian-details">
                <summary>Viewport markers</summary>
                <div className="cartesian-section-content">
                    <label className="cartesian-joint-option">
                        <input type="checkbox" checked={workspace.showCurrentPose}
                            onChange={event => updateWorkspace(robot.name, {showCurrentPose: event.target.checked})} />
                        Current TCP
                    </label>
                    <label className="cartesian-joint-option">
                        <input type="checkbox" checked={workspace.showTargetPose}
                            onChange={event => updateWorkspace(robot.name, {showTargetPose: event.target.checked})} />
                        Target TCP (yellow centre)
                    </label>
                    <label className="cartesian-joint-option">
                        <input type="checkbox" checked={workspace.showGizmo} disabled={workspace.dragging}
                            onChange={event => updateWorkspace(robot.name, {showGizmo: event.target.checked})} />
                        Interactive gizmo
                    </label>
                    <label className="cartesian-setting-row"><span>Gizmo mode</span>
                        <select value={workspace.gizmoMode} disabled={workspace.dragging}
                            onChange={event => updateWorkspace(robot.name, {gizmoMode: event.target.value === "rotate" ? "rotate" : "translate"})}>
                            <option value="translate">Translate</option><option value="rotate">Rotate</option>
                        </select>
                    </label>
                    <label className="cartesian-setting-row"><span>Translation snap</span>
                        <select value={workspace.translationSnap ?? 0} disabled={workspace.dragging}
                            onChange={event => updateWorkspace(robot.name, {translationSnap: Number(event.target.value) || null})}>
                            <option value={0}>Off</option>{[1,5,10,50].map(mm => <option key={mm} value={mm/1000}>{mm} mm</option>)}
                        </select>
                    </label>
                    <label className="cartesian-setting-row"><span>Rotation snap</span>
                        <select value={workspace.rotationSnap ?? 0} disabled={workspace.dragging}
                            onChange={event => updateWorkspace(robot.name, {rotationSnap: Number(event.target.value) || null})}>
                            <option value={0}>Off</option>{[1,5,15,45].map(deg => <option key={deg} value={deg*Math.PI/180}>{deg}°</option>)}
                        </select>
                    </label>
                    <div className="cartesian-muted">Gizmo axes follow the movement frame below. Dragging edits the target only.</div>
                    <div className="cartesian-muted">Small axes: reference frame. Dashed line: position error.</div>
                </div>
            </details>
            <details className="cartesian-details">
                <summary>Relative movement</summary>

                <div className="cartesian-section-content">
                    <label className="cartesian-setting-row">
                        <span>Movement frame</span>

                        <select
                            value={movementFrame}
                            disabled={disabled}
                            onChange={event =>
                                setMovementFrame(
                                    event.target.value as
                                        "reference" | "tool",
                                )
                            }
                        >
                            <option value="reference">
                                Reference
                            </option>

                            <option value="tool">
                                Tool
                            </option>
                        </select>
                    </label>

                    <label className="cartesian-setting-row">
                        <span>Translation step (m)</span>

                        <CartesianNumericField
                            value={translationStep}
                            disabled={disabled}
                            step={0.005}
                            onChange={value =>
                                setTranslationStep(
                                    Math.max(value, 0.0001),
                                )
                            }
                        />
                    </label>

                    <label className="cartesian-setting-row">
                        <span>Rotation step (°)</span>

                        <CartesianNumericField
                            value={rotationStep}
                            disabled={disabled}
                            decimals={2}
                            step={1}
                            onChange={value =>
                                setRotationStep(
                                    Math.max(value, 0.01),
                                )
                            }
                        />
                    </label>

                    <div className="cartesian-jog-grid">
                        {["X", "Y", "Z"].map((axis, index) => (
                            <JogRow
                                key={axis}
                                label={axis}
                                disabled={
                                    disabled
                                    || options.mode === "orientation"
                                }
                                onMinus={() =>
                                    jog(index, -1, false)
                                }
                                onPlus={() =>
                                    jog(index, 1, false)
                                }
                            />
                        ))}

                        {["Roll", "Pitch", "Yaw"].map(
                            (axis, index) => (
                                <JogRow
                                    key={axis}
                                    label={axis}
                                    disabled={
                                        disabled
                                        || options.mode === "position"
                                    }
                                    onMinus={() =>
                                        jog(index, -1, true)
                                    }
                                    onPlus={() =>
                                        jog(index, 1, true)
                                    }
                                />
                            ),
                        )}
                    </div>

                    <div className="cartesian-muted">
                        Adjusts the target only.
                        Solve and apply to execute.
                    </div>
                </div>
            </details>

            <details className="cartesian-details">
                <summary>Tool centre point</summary>

                <div className="cartesian-section-content">
                    <CartesianPoseEditor
                        value={tool}
                        showCurrent={false}
                        disabled={disabled}
                        onChange={setTool}
                    />

                    <button
                        className="cartesian-secondary-button"
                        disabled={disabled}
                        onClick={() =>
                            setTool(identityPose())
                        }
                    >
                        Reset tool offset
                    </button>

                    <div className="cartesian-muted">
                        TCP offset relative to the selected body.
                    </div>
                </div>
            </details>

            <details className="cartesian-details">
                <summary>
                    Joint selection
                    {" "}
                    ({effectiveJoints.length})
                </summary>

                <div className="cartesian-section-content">
                    {capabilities.default_ik_joint_names
                        .map(name => (
                            <label
                                className="cartesian-joint-option"
                                key={name}
                            >
                                <input
                                    type="checkbox"
                                    checked={
                                        selectedJoints.includes(name)
                                        && !locked.has(name)
                                    }
                                    disabled={
                                        disabled || locked.has(name)
                                    }
                                    onChange={() =>
                                        toggleJoint(name)
                                    }
                                />

                                <span>{name}</span>

                                {locked.has(name) && (
                                    <small>Locked</small>
                                )}
                            </label>
                        ))}

                    <button
                        className="cartesian-secondary-button"
                        disabled={disabled}
                        onClick={() => setSelectedJoints(
                            capabilities.default_ik_joint_names,
                        )}
                    >
                        Select all controllable joints
                    </button>
                </div>
            </details>

            <details className="cartesian-details">
                <summary>Solver configuration</summary>

                <IKSolverSettings
                    options={options}
                    defaults={
                        capabilities.inverse_kinematics
                            .default_options
                    }
                    disabled={disabled}
                    onChange={setOptions}
                />
            </details>

            <details className="cartesian-details">
                <summary>Jacobian diagnostics</summary>

                <JacobianDiagnostics
                    result={jacobian}
                    busy={calculatingJacobian}
                    disabled={
                        disabled
                        || effectiveJoints.length === 0
                    }
                    onRefresh={() =>
                        void refreshJacobian()
                    }
                />
            </details>

            <div className="cartesian-action-row">
                <button
                    className="cartesian-primary-button"
                    disabled={
                        disabled
                        || !state
                        || !currentPose
                        || effectiveJoints.length === 0
                    }
                    onClick={() => void solve()}
                >
                    {solving ? "Solving..." : "Solve IK"}
                </button>

                <button
                    className="cartesian-apply-button"
                    disabled={
                        disabled || solving || !connected
                        || invalidReason !== null
                    }
                    title={invalidReason ?? undefined}
                    onClick={applySolution}
                >
                    Apply solution
                </button>
            </div>

            {error && (
                <div className="cartesian-error">
                    {error}
                </div>
            )}

            {notice && (
                <div className="cartesian-information">
                    {notice}
                </div>
            )}

            {solution && (
                <IKSolution
                    result={solution.result}
                    invalidReason={invalidReason}
                />
            )}

            <div className="cartesian-muted">
                IK preview is non-actuating.
                Applied solutions are joint position targets,
                not collision-checked Cartesian trajectories.
            </div>
        </div>
    );
}

function JogRow({
    label,
    disabled,
    onMinus,
    onPlus,
}: {
    label: string;
    disabled: boolean;
    onMinus: () => void;
    onPlus: () => void;
}) {
    return (
        <>
            <span>{label}</span>

            <button
                disabled={disabled}
                onClick={onMinus}
            >
                −
            </button>

            <button
                disabled={disabled}
                onClick={onPlus}
            >
                +
            </button>
        </>
    );
}
