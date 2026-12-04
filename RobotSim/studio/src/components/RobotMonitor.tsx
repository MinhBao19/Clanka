import {
    useEffect,
    useState,
} from "react";

import type {
    ReactNode,
} from "react";

import {
    Activity,
    Gauge,
    Box,
    Clock,
    Search,
    Pause,
    Play,
} from "lucide-react";

import type {
    RobotInfo,
    RobotStateResponse,
} from "../types/robotsim";

import type {
    AngularUnit,
} from "../control/jointUnits";

import {
    formatNumber,
    formatVector,
    formatRange,
    formatJointMeasurement,
    formatOrientation,
    getRangeFraction,
    isOutsideRange,
} from "../utils/robotFormatting";

interface RobotMonitorProps {
    robot: RobotInfo;

    state: RobotStateResponse | undefined;
}

interface MonitorSectionProps {
    title: string;

    icon: ReactNode;

    count?: number;

    defaultOpen?: boolean;

    children: ReactNode;
}

function MonitorSection({
    title,
    icon,
    count,
    defaultOpen = true,
    children,
}: MonitorSectionProps) {
    return (
        <details
            className="monitor-section"
            open={defaultOpen || undefined}
        >
            <summary>
                {icon}

                <strong>{title}</strong>

                {count !== undefined && (
                    <span className="section-count">
                        {count}
                    </span>
                )}
            </summary>

            <div className="monitor-section-content">
                {children}
            </div>
        </details>
    );
}

function Readout({
    label,
    value,
    warning = false,
}: {
    label: string;
    value: ReactNode;
    warning?: boolean;
}) {
    return (
        <div className="monitor-readout">
            <span>{label}</span>

            <strong
                className={
                    warning
                        ? "numeric monitor-warning"
                        : "numeric"
                }
            >
                {value}
            </strong>
        </div>
    );
}

function RangeIndicator({
    value,
    range,
}: {
    value: number;
    range: [number, number] | null;
}) {
    const fraction = getRangeFraction(value, range);

    if (fraction === null || !range) {
        return null;
    }

    const outside = isOutsideRange(value, range);

    return (
        <div className="monitor-range-container">
            <div
                className={[
                    "monitor-range-track",
                    outside ? "range-warning" : "",
                ].join(" ")}
            >
                <div
                    className="monitor-range-marker"
                    style={{
                        left: `${fraction * 100}%`,
                    }}
                />
            </div>

            <div className="monitor-range-labels">
                <span>
                    {formatNumber(range[0], 3)}
                </span>

                <span>
                    {formatNumber(range[1], 3)}
                </span>
            </div>
        </div>
    );
}

export default function RobotMonitor({
    robot,
    state,
}: RobotMonitorProps) {
    const [angularUnit, setAngularUnit] =
        useState<AngularUnit>("rad");

    const [orientationMode, setOrientationMode] =
        useState<"quaternion" | "euler">("quaternion");

    const [query, setQuery] = useState("");

    const [frozen, setFrozen] = useState(false);

    const [frozenState, setFrozenState] =
        useState<RobotStateResponse | undefined>();

    const [now, setNow] = useState(
        Date.now() / 1000,
    );

    useEffect(() => {
        const timer = window.setInterval(() => {
            setNow(Date.now() / 1000);
        }, 500);

        return () => window.clearInterval(timer);
    }, []);

    const displayed = frozen
        ? frozenState
        : state;

    const observation = displayed?.state;

    const filter = query.trim().toLowerCase();

    function matches(...values: string[]) {
        return values.some(
            value => value.toLowerCase().includes(filter),
        );
    }

    function toggleFreeze() {
        if (frozen) {
            setFrozen(false);
            setFrozenState(undefined);
        } else {
            setFrozenState(state);
            setFrozen(true);
        }
    }

    const joints = robot.metadata.joints.filter(
        joint => matches(
            joint.name,
            joint.type,
            joint.body_name,
        ),
    );

    const actuators = robot.metadata.actuators.filter(
        actuator => matches(
            actuator.name,
            actuator.capability,
            actuator.transmission,
            actuator.target_name ?? "",
        ),
    );

    const bodies = robot.metadata.bodies.filter(
        body => matches(body.name),
    );

    const timestampOffset =
        state === undefined
            ? undefined
            : now - state.received_at;

    const stale =
        timestampOffset !== undefined
        && timestampOffset > 2;

    return (
        <div className="robot-monitor">
            <div className="panel-section">
                <div className="section-label">
                    OBSERVATION SETTINGS
                </div>

                <div className="monitor-status-row">
                    <span
                        className={[
                            "monitor-status-dot",
                            !state || stale
                                ? "stale"
                                : "",
                        ].join(" ")}
                    />

                    <span>
                        {!state
                            ? "Waiting for state"
                            : stale
                                ? "State may be stale"
                                : frozen
                                    ? "Display frozen"
                                    : "Receiving state"}
                    </span>

                    <button
                        onClick={toggleFreeze}
                        disabled={!state && !frozen}
                        title="Freeze display without pausing physics"
                    >
                        {frozen
                            ? <Play size={13} />
                            : <Pause size={13} />}

                        {frozen ? "Live" : "Freeze"}
                    </button>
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
                    <span>Orientation</span>

                    <select
                        value={orientationMode}
                        onChange={event =>
                            setOrientationMode(
                                event.target.value as
                                    "quaternion" | "euler",
                            )
                        }
                    >
                        <option value="quaternion">
                            Quaternion
                        </option>

                        <option value="euler">
                            Roll / Pitch / Yaw
                        </option>
                    </select>
                </div>

                <div className="monitor-search">
                    <Search size={14} />

                    <input
                        type="search"
                        value={query}
                        placeholder="Filter robot components..."
                        onChange={event =>
                            setQuery(event.target.value)
                        }
                    />
                </div>
            </div>

            <MonitorSection
                title="Simulation state"
                icon={<Clock size={15} />}
            >
                <Readout
                    label="Source"
                    value={displayed?.source ?? "—"}
                />

                <Readout
                    label="Simulation time"
                    value={
                        observation
                            ? `${formatNumber(
                                observation.time,
                                3,
                            )} s`
                            : "—"
                    }
                />

                <Readout
                    label="Timestamp offset"
                    value={
                        timestampOffset === undefined
                            ? "—"
                            : `${formatNumber(
                                timestampOffset,
                                3,
                            )} s`
                    }
                    warning={stale}
                />

                <Readout
                    label="Scene contacts"
                    value={observation?.contact_count ?? "—"}
                />

                <div className="inspector-note">
                    Contact count includes the entire
                    simulation scene. Timestamp offset
                    assumes synchronised clocks and is
                    not a measured network latency.
                </div>
            </MonitorSection>

            <MonitorSection
                title="Joint states"
                icon={<Activity size={15} />}
                count={joints.length}
            >
                {joints.map(joint => {
                    const measured =
                        observation?.joints[joint.name];

                    const scalarPosition =
                        typeof measured?.position === "number"
                            ? measured.position
                            : undefined;

                    const outside =
                        scalarPosition !== undefined
                        && joint.limited
                        && isOutsideRange(
                            scalarPosition,
                            joint.position_range,
                        );

                    const scale =
                        angularUnit === "deg"
                        && (
                            joint.type === "revolute"
                            || joint.type === "continuous"
                        )
                            ? 180 / Math.PI
                            : 1;

                    const range:
                        [number, number] | null =
                        joint.limited && joint.position_range
                            ? [
                                joint.position_range[0] * scale,
                                joint.position_range[1] * scale,
                            ]
                            : null;

                    return (
                        <div
                            className="monitor-item"
                            key={joint.name}
                        >
                            <div className="monitor-item-heading">
                                <strong>{joint.name}</strong>

                                <span className="monitor-badge">
                                    {joint.type}
                                </span>
                            </div>

                            <Readout
                                label="Position"
                                value={formatJointMeasurement(
                                    measured?.position,
                                    joint,
                                    angularUnit,
                                    0,
                                )}
                                warning={outside}
                            />

                            <Readout
                                label="Velocity"
                                value={formatJointMeasurement(
                                    measured?.velocity,
                                    joint,
                                    angularUnit,
                                    1,
                                )}
                            />

                            <Readout
                                label="Acceleration"
                                value={formatJointMeasurement(
                                    measured?.acceleration,
                                    joint,
                                    angularUnit,
                                    2,
                                )}
                            />

                            {scalarPosition !== undefined && (
                                <RangeIndicator
                                    value={scalarPosition * scale}
                                    range={range}
                                />
                            )}

                            {outside && (
                                <div className="monitor-warning">
                                    Position outside configured limit
                                </div>
                            )}
                        </div>
                    );
                })}

                {joints.length === 0 && (
                    <div className="inspector-note">
                        No matching joints.
                    </div>
                )}
            </MonitorSection>

            <MonitorSection
                title="Actuator states"
                icon={<Gauge size={15} />}
                count={actuators.length}
                defaultOpen={false}
            >
                {actuators.map(actuator => {
                    const measured =
                        observation?.actuators[actuator.name];

                    const controlRange =
                        actuator.control_limited
                            ? actuator.control_range
                            : null;

                    const forceRange =
                        actuator.force_limited
                            ? actuator.force_range
                            : null;

                    return (
                        <div
                            className="monitor-item"
                            key={actuator.name}
                        >
                            <div className="monitor-item-heading">
                                <strong>{actuator.name}</strong>

                                <span className="monitor-badge">
                                    {actuator.capability}
                                </span>
                            </div>

                            <Readout
                                label="Transmission"
                                value={actuator.transmission}
                            />

                            <Readout
                                label="Target"
                                value={actuator.target_name ?? "—"}
                            />

                            <Readout
                                label="Control"
                                value={formatNumber(
                                    measured?.control,
                                )}
                                warning={
                                    measured !== undefined
                                    && isOutsideRange(
                                        measured.control,
                                        controlRange,
                                    )
                                }
                            />

                            {measured && (
                                <RangeIndicator
                                    value={measured.control}
                                    range={controlRange}
                                />
                            )}

                            <Readout
                                label="Actuator force"
                                value={formatNumber(
                                    measured?.force,
                                )}
                                warning={
                                    measured !== undefined
                                    && isOutsideRange(
                                        measured.force,
                                        forceRange,
                                    )
                                }
                            />

                            {measured && (
                                <RangeIndicator
                                    value={measured.force}
                                    range={forceRange}
                                />
                            )}

                            <Readout
                                label="Control limits"
                                value={formatRange(controlRange)}
                            />

                            <Readout
                                label="Force limits"
                                value={formatRange(forceRange)}
                            />
                        </div>
                    );
                })}

                <div className="inspector-note">
                    Values use native actuator coordinates.
                    Control is not necessarily a joint angle,
                    and actuator force is not necessarily
                    joint torque.
                </div>
            </MonitorSection>

            <MonitorSection
                title="Body poses"
                icon={<Box size={15} />}
                count={bodies.length}
                defaultOpen={false}
            >
                {bodies.map(body => {
                    const pose =
                        observation?.bodies[body.name];

                    return (
                        <div
                            className="monitor-item"
                            key={body.name}
                        >
                            <div className="monitor-item-heading">
                                <strong>{body.name}</strong>

                                <span className="monitor-badge">
                                    WORLD
                                </span>
                            </div>

                            <Readout
                                label="Position (m)"
                                value={formatVector(
                                    pose?.position,
                                )}
                            />

                            <Readout
                                label={
                                    orientationMode === "quaternion"
                                        ? "Quaternion XYZW"
                                        : "Roll / Pitch / Yaw"
                                }
                                value={
                                    pose
                                        ? formatOrientation(
                                            pose.orientation,
                                            orientationMode,
                                            angularUnit,
                                        )
                                        : "—"
                                }
                            />
                        </div>
                    );
                })}

                <div className="inspector-note">
                    Poses are expressed in the simulation
                    world frame. Euler angles use the
                    ZYX rotation convention.
                </div>
            </MonitorSection>
        </div>
    );
}
