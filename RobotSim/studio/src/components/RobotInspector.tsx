import {
    useEffect,
    useRef,
    useState,
} from "react";

import {
    SlidersHorizontal,
    Bot,
    Hand,
    Lock,
    Unlock,
    RotateCcw,
} from "lucide-react";

import { api } from "../api/client";

import JointControl from "./JointControl";
import RobotMonitor from "./RobotMonitor";
import RobotMetadata from "./RobotMetadata";
import CartesianControl from "./CartesianControl";

import {
    Activity,
    ListTree,
} from "lucide-react";

import {
    JointCommandQueue,
} from "../control/JointCommandQueue";

import type {
    JointTargets,
} from "../control/JointCommandQueue";

import type {
    AngularUnit,
    CommandMode,
} from "../control/jointUnits";

import {
    isValidJointTarget,
} from "../control/jointUnits";

import type {
    Entity,
    RobotInfo,
    RobotStateResponse,
} from "../types/robotsim";

interface RobotInspectorProps {
    entity: Entity | null;

    state: RobotStateResponse | undefined;

    connected: boolean;
    onError: (message: string) => void;
}

interface RobotControlsProps {
    name: string;

    state: RobotStateResponse | undefined;

    connected: boolean;
    onError: (message: string) => void;
}

type InspectorTab =
    | "control"
    | "cartesian"
    | "monitor"
    | "metadata";

const UNIT_STORAGE_KEY =
    "robotsim.inspector.angularUnit";

const MODE_STORAGE_KEY =
    "robotsim.inspector.commandMode";

function loadAngularUnit(): AngularUnit {
    try {
        return localStorage.getItem(UNIT_STORAGE_KEY)
            === "deg"
            ? "deg"
            : "rad";
    } catch {
        return "rad";
    }
}

function loadCommandMode(): CommandMode {
    try {
        return localStorage.getItem(MODE_STORAGE_KEY)
            === "live"
            ? "live"
            : "release";
    } catch {
        return "release";
    }
}

function RobotControls({
    name,
    state,
    connected,
    onError,
}: RobotControlsProps) {

    const [robot, setRobot] =
        useState<RobotInfo | null>(null);
    
    const [activeTab, setActiveTab] =
        useState<InspectorTab>("control");

    const [loading, setLoading] = useState(true);

    const [angularUnit, setAngularUnit] =
        useState<AngularUnit>(loadAngularUnit);

    const [commandMode, setCommandMode] =
        useState<CommandMode>(loadCommandMode);

    const [commanded, setCommanded] =
        useState<JointTargets>({});

    const [locked, setLocked] =
        useState<Set<string>>(new Set());

    const [busy, setBusy] = useState(false);

    const [holding, setHolding] = useState(false);

    const [feedback, setFeedback] =
        useState("No Studio commands sent");

    const [failed, setFailed] = useState(false);

    const queueRef =
        useRef<JointCommandQueue | null>(null);

    const mountedRef = useRef(false);

    const holdingRef = useRef(false);

    const lockedRef = useRef<Set<string>>(new Set());

    const previousTimeRef = useRef<number | null>(null);

    const errorRef = useRef(onError);

    errorRef.current = onError;

    useEffect(() => {
        let cancelled = false;

        setLoading(true);

        void api.robot(name)
            .then(result => {
                if (cancelled) return;

                setRobot(result);
                setLoading(false);
            })
            .catch(error => {
                if (cancelled) return;

                setLoading(false);

                errorRef.current(String(error));
            });

        return () => {
            cancelled = true;
        };

    }, [name]);

    useEffect(() => {
        mountedRef.current = true;

        const queue = new JointCommandQueue({
            frequency: 20,

            send: async targets => {
                const result = await api.setJointPositions(
                    name,
                    targets,
                );

                if (!result.accepted) {
                    throw new Error("Command not accepted");
                }
            },

            onAccepted: targets => {
                setCommanded(previous => ({
                    ...previous,
                    ...targets,
                }));

                setFailed(false);

                setFeedback(
                    `Accepted ${Object.keys(targets).length} joint target(s)`,
                );
            },

            onRejected: (_, error) => {
                setFailed(true);

                setFeedback("Joint command failed");

                errorRef.current(String(error));
            },

            onBusy: setBusy,
        });

        queueRef.current = queue;

        return () => {
            mountedRef.current = false;

            queue.dispose();

            queueRef.current = null;
        };

    }, [name]);

    useEffect(() => {
        const time = state?.state.time;

        if (time === undefined) return;

        const previous = previousTimeRef.current;

        if (
            previous !== null
            && time < previous - 1e-9
        ) {
            setCommanded({});

            setFeedback(
                "Simulation time reset; Studio targets cleared",
            );

            setFailed(false);
        }

        previousTimeRef.current = time;

    }, [state?.state.time]);

    useEffect(() => {
        try {
            localStorage.setItem(
                UNIT_STORAGE_KEY,
                angularUnit,
            );
        } catch {
            // Storage may be unavailable.
        }

    }, [angularUnit]);

    useEffect(() => {
        try {
            localStorage.setItem(
                MODE_STORAGE_KEY,
                commandMode,
            );
        } catch {
            // Storage may be unavailable.
        }

    }, [commandMode]);

    const joints = robot?.metadata.joints.filter(
        joint =>
            robot.controllable_joint_names.includes(
                joint.name,
            )
            && joint.position_count === 1
            && joint.dof_count === 1,
    ) ?? [];

    function commandJoint(
        jointName: string,
        value: number,
        immediate: boolean,
    ) {
        if (holdingRef.current) return;

        if (lockedRef.current.has(jointName)) return;

        const joint = joints.find(
            item => item.name === jointName,
        );

        if (!joint || !isValidJointTarget(joint, value)) {
            errorRef.current(
                `Invalid target for ${jointName}`,
            );

            return;
        }

        queueRef.current?.enqueue(
            { [jointName]: value },
            immediate,
        );
    }
    function applyCartesianTargets(
        targets: JointTargets,
    ): void {
        const queue = queueRef.current;

        if (!queue) {
            throw new Error(
                "Joint command queue is unavailable.",
            );
        }

        if (queue.busy || holdingRef.current) {
            throw new Error(
                "Another joint command is pending.",
            );
        }

        if (Object.keys(targets).length === 0) {
            throw new Error("Empty Cartesian solution.");
        }

        for (const [name, value] of Object.entries(targets)) {
            if (lockedRef.current.has(name)) {
                throw new Error(
                    `Joint ${name} is locked.`,
                );
            }

            if (
                !robot?.controllable_joint_names
                    .includes(name)
            ) {
                throw new Error(
                    `Joint ${name} is not controllable.`,
                );
            }

            if (!joints.some(joint => joint.name === name && isValidJointTarget(joint, value))) {
                throw new Error(
                    `Invalid joint target for ${name}.`,
                );
            }
        }

        queue.enqueue(targets, true);
    }

    function toggleLock(jointName: string) {
        const next = new Set(lockedRef.current);

        if (next.has(jointName)) {
            next.delete(jointName);
        } else {
            next.add(jointName);

            queueRef.current?.removePending(jointName);
        }

        lockedRef.current = next;

        setLocked(next);
    }

    function lockAll() {
        const next = new Set(
            joints.map(joint => joint.name),
        );

        for (const jointName of next) {
            queueRef.current?.removePending(jointName);
        }

        lockedRef.current = next;

        setLocked(next);
    }

    function unlockAll() {
        const next = new Set<string>();

        lockedRef.current = next;

        setLocked(next);
    }

    function restoreDefaults() {
        if (holdingRef.current) return;

        const targets: JointTargets = {};

        for (const joint of joints) {
            if (lockedRef.current.has(joint.name)) {
                continue;
            }

            const value = joint.default_position[0];

            if (
                value !== undefined
                && isValidJointTarget(joint, value)
            ) {
                targets[joint.name] = value;
            }
        }

        if (Object.keys(targets).length > 0) {
            queueRef.current?.enqueue(targets, true);
        }
    }

    async function holdPosition() {
        if (
            queueRef.current?.busy
            || holdingRef.current
        ) {
            return;
        }

        holdingRef.current = true;

        setHolding(true);

        try {
            const result = await api.hold(name);

            if (!result.accepted) {
                throw new Error("Hold command not accepted");
            }

            if (!mountedRef.current) return;

            // The hold endpoint does not return the exact
            // joint targets captured by the backend.
            setCommanded({});

            setFailed(false);

            setFeedback("Hold position accepted");

        } catch (error) {
            if (!mountedRef.current) return;

            setFailed(true);

            setFeedback("Hold command failed");

            errorRef.current(String(error));

        } finally {
            holdingRef.current = false;

            if (mountedRef.current) {
                setHolding(false);
            }
        }
    }

    function clearTargets() {
        setCommanded({});

        setFeedback("Studio target history cleared");

        setFailed(false);
    }

    if (loading) {
        return (
            <div className="empty-panel">
                Loading robot metadata...
            </div>
        );
    }

    if (!robot) {
        return (
            <div className="empty-panel">
                Robot metadata unavailable.
            </div>
        );
    }

    const allLocked =
        joints.length > 0
        && joints.every(joint => locked.has(joint.name));

    return (
        <>
            <div
                className="inspector-tabs cartesian-tab-grid"
                role="group"
                aria-label="Inspector views"
            >
                <button
                    className={
                        activeTab === "control"
                            ? "active"
                            : ""
                    }
                    aria-pressed={activeTab === "control"}
                    onClick={() => setActiveTab("control")}
                >
                    <SlidersHorizontal size={14} />

                    Control
                </button>
                <button
                    type="button"
                    className={
                        activeTab === "cartesian" ? "active" : ""
                    }
                    aria-pressed={activeTab === "cartesian"}
                    onClick={() => setActiveTab("cartesian")}
                >
                    Cartesian
                </button>

                <button
                    className={
                        activeTab === "monitor"
                            ? "active"
                            : ""
                    }
                    aria-pressed={activeTab === "monitor"}
                    onClick={() => setActiveTab("monitor")}
                >
                    <Activity size={14} />

                    Monitor
                </button>

                <button
                    className={
                        activeTab === "metadata"
                            ? "active"
                            : ""
                    }
                    aria-pressed={activeTab === "metadata"}
                    onClick={() => setActiveTab("metadata")}
                >
                    <ListTree size={14} />


                    Metadata
                </button>
            </div>

            <div
                className="inspector-tab-content"
                hidden={activeTab !== "control"}
            >
                <div className="panel-section">
                    <div className="section-label">
                        ROBOT INFORMATION
                </div>

                <div className="property-row">
                    <span>Source</span>

                    <strong>{robot.source}</strong>
                </div>

                <div className="property-row">
                    <span>Total joints</span>

                    <strong>
                        {robot.metadata.joints.length}
                    </strong>
                </div>

                <div className="property-row">
                    <span>Position controlled</span>

                    <strong>{joints.length}</strong>
                </div>

                <div className="property-row">
                    <span>Locked controls</span>

                    <strong>{locked.size}</strong>
                </div>

                <div className="property-row">
                    <span>State feedback</span>

                    <strong className={
                        state
                            ? "state-available"
                            : "state-unavailable"
                    }>
                        {state ? "Available" : "Waiting"}
                    </strong>
                </div>
            </div>

            <div className="panel-section">
                <div className="section-label">
                    JOINT CONTROL SETTINGS
                </div>

                <div className="inspector-setting-row">
                    <span>Angular units</span>

                    <div className="segmented-control">
                        <button
                            className={
                                angularUnit === "rad"
                                    ? "active"
                                    : ""
                            }
                            onClick={() =>
                                setAngularUnit("rad")
                            }
                        >
                            rad
                        </button>

                        <button
                            className={
                                angularUnit === "deg"
                                    ? "active"
                                    : ""
                            }
                            onClick={() =>
                                setAngularUnit("deg")
                            }
                        >
                            deg
                        </button>
                    </div>
                </div>

                <div className="inspector-setting-row">
                    <span>Command mode</span>

                    <div className="segmented-control">
                        <button
                            className={
                                commandMode === "release"
                                    ? "active"
                                    : ""
                            }
                            onClick={() =>
                                setCommandMode("release")
                            }
                            disabled={busy || holding}
                        >
                            Release
                        </button>

                        <button
                            className={
                                commandMode === "live"
                                    ? "active"
                                    : ""
                            }
                            onClick={() =>
                                setCommandMode("live")
                            }
                            disabled={busy || holding}
                        >
                            Live
                        </button>
                    </div>
                </div>

                <div className="inspector-note">
                    {commandMode === "release"
                        ? "Slider commands are sent when released."
                        : "Slider commands are coalesced at up to 20 Hz during dragging."}
                </div>

                <div className="inspector-action-row">
                    <button
                        onClick={
                            allLocked
                                ? unlockAll
                                : lockAll
                        }
                        disabled={holding}
                    >
                        {allLocked
                            ? <Unlock size={14} />
                            : <Lock size={14} />}

                        {allLocked
                            ? "Unlock all"
                            : "Lock all"}
                    </button>

                    <button
                        onClick={restoreDefaults}
                        disabled={
                            holding
                            || allLocked
                            || joints.length === 0
                        }
                    >
                        <RotateCcw size={14} />

                        Defaults
                    </button>
                </div>
            </div>

            <div className="panel-section">
                <div className="section-label">
                    JOINT POSITION CONTROL
                </div>

                <div className="joint-marker-legend">
                    <span>
                        <i className="legend-measured" />

                        Measured
                    </span>

                    <span>
                        <i className="legend-target" />

                        Studio target
                    </span>
                </div>

                {joints.length === 0 && (
                    <div className="inspector-note">
                        No scalar position-controlled joints.
                    </div>
                )}

                {joints.map(joint => (
                    <JointControl
                        key={`${name}/${joint.name}`}
                        joint={joint}
                        state={
                            state?.state.joints[joint.name]
                        }
                        commanded={commanded[joint.name]}
                        angularUnit={angularUnit}
                        commandMode={commandMode}
                        locked={locked.has(joint.name)}
                        disabled={holding}
                        onLock={() =>
                            toggleLock(joint.name)
                        }
                        onCommand={(value, immediate) =>
                            commandJoint(
                                joint.name,
                                value,
                                immediate,
                            )
                        }
                    />
                ))}
            </div>

            <div className="panel-section">
                <div className="section-label">
                    ROBOT COMMANDS
                </div>

                <button
                    className="full-width"
                    disabled={busy || holding}
                    onClick={() => void holdPosition()}
                >
                    <Hand size={15} />

                    {holding
                        ? "Holding..."
                        : "Hold position"}
                </button>

                <button
                    className="full-width clear-targets-button"
                    disabled={busy || holding}
                    onClick={clearTargets}
                >
                    Clear Studio targets
                </button>

                <div
                    className={[
                        "command-feedback",
                        failed ? "failed" : "",
                        busy || holding ? "pending" : "",
                    ].join(" ")}
                >
                    <span className="command-status-dot" />

                    {busy
                        ? "Sending joint commands..."
                        : holding
                            ? "Sending hold command..."
                            : feedback}
                </div>

                                <div className="inspector-note">
                    Studio targets represent commands accepted
                    from this inspector, not authoritative
                    actuator targets from external controllers.
                </div>
            </div>
        </div>
        <div
            className="inspector-tab-content"
            hidden={activeTab !== "cartesian"}
        >
            <CartesianControl
                key={robot.name}
                robot={robot}
                state={state?.state}
                locked={locked}
                connected={connected}
                commandBusy={busy || holding}
                active={activeTab === "cartesian"}
                onApply={applyCartesianTargets}
            />
        </div>

        <div
            className="inspector-tab-content"
            hidden={activeTab !== "monitor"}
        >
            <RobotMonitor
                robot={robot}
                state={state}
            />
        </div>

        <div
            className="inspector-tab-content"
            hidden={activeTab !== "metadata"}
        >
            <RobotMetadata robot={robot} />
        </div>
    </>
    );
}

export default function RobotInspector({
    entity,
    state,
    connected,
    onError,
}: RobotInspectorProps) {

    const isRobot = entity?.type === "robot";

    return (
        <aside className="panel inspector-panel">
            <div className="panel-heading">
                <SlidersHorizontal size={15} />

                INSPECTOR
            </div>

            {!entity ? (
                <div className="empty-panel">
                    Select an entity from the scene explorer
                    or viewport.
                </div>
            ) : (
                <>
                    <div className="inspector-title">
                        {isRobot && <Bot size={22} />}

                        <div>
                            <strong>{entity.name}</strong>

                            <small>{entity.type}</small>
                        </div>
                    </div>

                    <div className="panel-section">
                        <div className="section-label">
                            INITIAL TRANSFORM
                        </div>

                        {["X", "Y", "Z"].map(
                            (axis, index) => (
                                <div
                                    key={axis}
                                    className="property-row"
                                >
                                    <span>{axis}</span>

                                    <strong className="numeric">
                                        {entity.position[index]
                                            .toFixed(3)} m
                                    </strong>
                                </div>
                            ),
                        )}
                    </div>

                    {isRobot && (
                        <RobotControls
                            key={entity.id}
                            name={entity.name}
                            state={
                                state?.name === entity.name
                                    ? state
                                    : undefined
                            }
                            connected={connected}
                            onError={onError}
                        />
                    )}
                </>
            )}
        </aside>
    );
}
