import {
    useState,
} from "react";

import {
    Search,
    GitBranch,
    Cpu,
    Box,
    Settings2,
} from "lucide-react";

import type {
    ReactNode,
} from "react";

import type {
    RobotInfo,
    BodyInfo,
} from "../types/robotsim";

import {
    formatNumber,
    formatVector,
    formatRange,
} from "../utils/robotFormatting";

interface RobotMetadataProps {
    robot: RobotInfo;
}

function Property({
    label,
    value,
}: {
    label: string;
    value: ReactNode;
}) {
    return (
        <div className="monitor-readout">
            <span>{label}</span>

            <strong className="numeric">
                {value}
            </strong>
        </div>
    );
}

function MetadataSection({
    title,
    icon,
    children,
    defaultOpen = false,
}: {
    title: string;
    icon: ReactNode;
    children: ReactNode;
    defaultOpen?: boolean;
}) {
    return (
        <details
            className="monitor-section"
            open={defaultOpen || undefined}
        >
            <summary>
                {icon}

                <strong>{title}</strong>
            </summary>

            <div className="monitor-section-content">
                {children}
            </div>
        </details>
    );
}

function BodyTreeNode({
    body,
    childrenByParent,
    visited,
}: {
    body: BodyInfo;
    childrenByParent: Map<number, BodyInfo[]>;
    visited: Set<number>;
}) {
    if (visited.has(body.id)) {
        return (
            <div className="monitor-warning">
                Invalid cyclic body hierarchy
            </div>
        );
    }

    const nextVisited = new Set(visited);

    nextVisited.add(body.id);

    const children =
        childrenByParent.get(body.id) ?? [];

    if (children.length === 0) {
        return (
            <div className="body-tree-leaf">
                <Box size={12} />

                <span>{body.name}</span>
            </div>
        );
    }

    return (
        <details className="body-tree-node">
            <summary>
                <Box size={12} />

                <span>{body.name}</span>

                <small>{children.length}</small>
            </summary>

            <div className="body-tree-children">
                {children.map(child => (
                    <BodyTreeNode
                        key={child.id}
                        body={child}
                        childrenByParent={childrenByParent}
                        visited={nextVisited}
                    />
                ))}
            </div>
        </details>
    );
}

function BodyHierarchy({
    bodies,
}: {
    bodies: BodyInfo[];
}) {
    const bodyIds = new Set(
        bodies.map(body => body.id),
    );

    const childrenByParent =
        new Map<number, BodyInfo[]>();

    const roots: BodyInfo[] = [];

    for (const body of bodies) {
        if (
            body.parent_id === null
            || !bodyIds.has(body.parent_id)
        ) {
            roots.push(body);
            continue;
        }

        const children =
            childrenByParent.get(body.parent_id) ?? [];

        children.push(body);

        childrenByParent.set(
            body.parent_id,
            children,
        );
    }

    return (
        <div className="body-tree">
            {roots.map(root => (
                <BodyTreeNode
                    key={root.id}
                    body={root}
                    childrenByParent={childrenByParent}
                    visited={new Set()}
                />
            ))}

            {roots.length === 0 && (
                <div className="inspector-note">
                    No root bodies available.
                </div>
            )}
        </div>
    );
}

export default function RobotMetadata({
    robot,
}: RobotMetadataProps) {
    const [query, setQuery] = useState("");

    const metadata = robot.metadata;

    const filter = query.trim().toLowerCase();

    function matches(...values: string[]) {
        return values.some(
            value => value.toLowerCase().includes(filter),
        );
    }

    const joints = metadata.joints.filter(
        joint => matches(
            joint.name,
            joint.type,
            joint.body_name,
        ),
    );

    const actuators = metadata.actuators.filter(
        actuator => matches(
            actuator.name,
            actuator.capability,
            actuator.transmission,
            actuator.target_name ?? "",
        ),
    );

    const bodies = metadata.bodies.filter(
        body => matches(body.name),
    );

    const totalMass = metadata.bodies.reduce(
        (sum, body) => sum + body.mass,
        0,
    );

    const totalDOF = metadata.joints.reduce(
        (sum, joint) => sum + joint.dof_count,
        0,
    );

    const positionDimensions = metadata.joints.reduce(
        (sum, joint) => sum + joint.position_count,
        0,
    );

    return (
        <div className="robot-metadata">
            <div className="panel-section">
                <div className="section-label">
                    MODEL SUMMARY
                </div>

                <Property
                    label="Model"
                    value={metadata.name}
                />

                <Property
                    label="Source"
                    value={robot.source}
                />

                <Property
                    label="Joints"
                    value={metadata.joints.length}
                />

                <Property
                    label="Degrees of freedom"
                    value={totalDOF}
                />

                <Property
                    label="Position dimensions"
                    value={positionDimensions}
                />

                <Property
                    label="Actuators"
                    value={metadata.actuators.length}
                />

                <Property
                    label="Position-controlled joints"
                    value={
                        robot.controllable_joint_names.length
                    }
                />

                <Property
                    label="Bodies"
                    value={metadata.bodies.length}
                />

                <Property
                    label="Total body mass"
                    value={`${formatNumber(totalMass, 3)} kg`}
                />

                <div className="monitor-search">
                    <Search size={14} />

                    <input
                        type="search"
                        value={query}
                        placeholder="Filter metadata..."
                        onChange={event =>
                            setQuery(event.target.value)
                        }
                    />
                </div>
            </div>

            <MetadataSection
                title="Body hierarchy"
                icon={<GitBranch size={15} />}
                defaultOpen
            >
                <BodyHierarchy bodies={metadata.bodies} />

                <div className="inspector-note">
                    The hierarchy shows the complete
                    model, independently of the filter.
                </div>
            </MetadataSection>

            <MetadataSection
                title={`Joint definitions (${joints.length})`}
                icon={<Settings2 size={15} />}
            >
                {joints.map(joint => (
                    <details
                        className="metadata-item"
                        key={joint.name}
                    >
                        <summary>
                            <strong>{joint.name}</strong>

                            <span className="monitor-badge">
                                {joint.type}
                            </span>
                        </summary>

                        <div className="metadata-item-content">
                            <Property
                                label="ID"
                                value={joint.id}
                            />

                            <Property
                                label="Body"
                                value={joint.body_name}
                            />

                            <Property
                                label="Degrees of freedom"
                                value={joint.dof_count}
                            />

                            <Property
                                label="Position dimensions"
                                value={joint.position_count}
                            />

                            <Property
                                label="Position address"
                                value={joint.qpos_address}
                            />

                            <Property
                                label="Velocity address"
                                value={joint.qvel_address}
                            />

                            <Property
                                label="Local axis"
                                value={formatVector(joint.axis)}
                            />

                            <Property
                                label="Local position (m)"
                                value={formatVector(joint.position)}
                            />

                            <Property
                                label="Position limited"
                                value={joint.limited ? "Yes" : "No"}
                            />

                            <Property
                                label="Position range"
                                value={
                                    joint.limited
                                        ? formatRange(
                                            joint.position_range,
                                        )
                                        : "Unlimited"
                                }
                            />

                            <Property
                                label="Default position"
                                value={formatVector(
                                    joint.default_position,
                                )}
                            />

                            <Property
                                label="Position command"
                                value={
                                    robot.controllable_joint_names
                                        .includes(joint.name)
                                        ? "Supported"
                                        : "Not supported"
                                }
                            />
                        </div>
                    </details>
                ))}
            </MetadataSection>

            <MetadataSection
                title={`Actuator definitions (${actuators.length})`}
                icon={<Cpu size={15} />}
            >
                {actuators.map(actuator => (
                    <details
                        className="metadata-item"
                        key={actuator.name}
                    >
                        <summary>
                            <strong>{actuator.name}</strong>

                            <span className="monitor-badge">
                                {actuator.capability}
                            </span>
                        </summary>

                        <div className="metadata-item-content">
                            <Property
                                label="ID"
                                value={actuator.id}
                            />

                            <Property
                                label="Capability"
                                value={actuator.capability}
                            />

                            <Property
                                label="Transmission"
                                value={actuator.transmission}
                            />

                            <Property
                                label="Target"
                                value={actuator.target_name ?? "—"}
                            />

                            <Property
                                label="Joint"
                                value={actuator.joint_name ?? "—"}
                            />

                            <Property
                                label="Control range"
                                value={
                                    actuator.control_limited
                                        ? formatRange(
                                            actuator.control_range,
                                        )
                                        : "Unlimited"
                                }
                            />

                            <Property
                                label="Force range"
                                value={
                                    actuator.force_limited
                                        ? formatRange(
                                            actuator.force_range,
                                        )
                                        : "Unlimited"
                                }
                            />

                            <Property
                                label="Gear"
                                value={formatVector(actuator.gear)}
                            />

                            <Property
                                label="Gain type"
                                value={actuator.gain_type}
                            />

                            <Property
                                label="Bias type"
                                value={actuator.bias_type}
                            />

                            <Property
                                label="Dynamics type"
                                value={actuator.dynamics_type}
                            />

                            <Property
                                label="Gain parameters"
                                value={formatVector(
                                    actuator.gain_parameters,
                                )}
                            />

                            <Property
                                label="Bias parameters"
                                value={formatVector(
                                    actuator.bias_parameters,
                                )}
                            />

                            <Property
                                label="Dynamics parameters"
                                value={formatVector(
                                    actuator.dynamics_parameters,
                                )}
                            />
                        </div>
                    </details>
                ))}
            </MetadataSection>

            <MetadataSection
                title={`Body definitions (${bodies.length})`}
                icon={<Box size={15} />}
            >
                {bodies.map(body => (
                    <details
                        className="metadata-item"
                        key={body.name}
                    >
                        <summary>
                            <strong>{body.name}</strong>
                        </summary>

                        <div className="metadata-item-content">
                            <Property
                                label="ID"
                                value={body.id}
                            />

                            <Property
                                label="Parent"
                                value={body.parent_name ?? "World"}
                            />

                            <Property
                                label="Mass"
                                value={
                                    `${formatNumber(body.mass)} kg`
                                }
                            />

                            <Property
                                label="Principal inertia (kg·m²)"
                                value={formatVector(body.inertia, 8)}
                            />

                            <Property
                                label="Local position (m)"
                                value={formatVector(body.position)}
                            />

                            <Property
                                label="Local orientation XYZW"
                                value={formatVector(body.orientation)}
                            />

                            <Property
                                label="Joint IDs"
                                value={body.joint_ids.join(", ") || "—"}
                            />

                            <Property
                                label="Geometry count"
                                value={body.geometry_ids.length}
                            />
                        </div>
                    </details>
                ))}
            </MetadataSection>

            <div className="panel-section">
                <div className="inspector-note">
                    Names are robot-local. Numerical IDs
                    and state addresses refer to the
                    compiled simulation model. Metadata
                    uses native SI units and model
                    conventions.
                </div>
            </div>
        </div>
    );
}
