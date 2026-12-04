import {
    useState,
} from "react";

import type {
    JacobianResult,
} from "../types/kinematics";

type Component =
    | "full"
    | "linear"
    | "angular";

interface Props {
    result: JacobianResult | null;
    busy: boolean;
    disabled?: boolean;
    onRefresh: () => void;
}

export default function JacobianDiagnostics({
    result,
    busy,
    disabled = false,
    onRefresh,
}: Props) {
    const [component, setComponent] =
        useState<Component>("full");

    const diagnostics =
        result?.diagnostics[component];

    const matrix = result
        ? component === "linear"
            ? result.linear
            : component === "angular"
                ? result.angular
                : result.matrix
        : [];

    const labels = component === "linear"
        ? ["vx", "vy", "vz"]
        : component === "angular"
            ? ["wx", "wy", "wz"]
            : ["vx", "vy", "vz", "wx", "wy", "wz"];

    return (
        <div className="cartesian-section-content">
            <button
                className="cartesian-secondary-button"
                disabled={disabled || busy}
                onClick={onRefresh}
            >
                {busy
                    ? "Calculating..."
                    : "Calculate Jacobian"}
            </button>

            {result && diagnostics && (
                <>
                    <div className="cartesian-segmented">
                        {(["full", "linear", "angular"] as Component[]).map(value => (
                            <button
                                key={value}
                                className={
                                    component === value
                                        ? "active"
                                        : ""
                                }
                                onClick={() =>
                                    setComponent(value)
                                }
                            >
                                {value}
                            </button>
                        ))}
                    </div>

                    <div className="cartesian-metric">
                        <span>Dimensions</span>
                        <strong>
                            {diagnostics.rows}
                            {" × "}
                            {diagnostics.columns}
                        </strong>
                    </div>

                    <div className="cartesian-metric">
                        <span>Rank</span>
                        <strong>{diagnostics.rank}</strong>
                    </div>

                    <div className="cartesian-metric">
                        <span>Condition number</span>
                        <strong>
                            {diagnostics.condition_number === null
                                ? "∞"
                                : diagnostics.condition_number
                                    .toFixed(3)}
                        </strong>
                    </div>

                    <div className="cartesian-metric">
                        <span>Minimum singular value</span>
                        <strong>
                            {diagnostics.minimum_singular_value
                                .toExponential(3)}
                        </strong>
                    </div>

                    <div className="cartesian-metric">
                        <span>Full row rank</span>
                        <strong>
                            {diagnostics.full_row_rank
                                ? "Yes"
                                : "No"}
                        </strong>
                    </div>

                    <div className={
                        "cartesian-status "
                        + (diagnostics.rank_deficient
                            ? "status-warning"
                            : "status-success")
                    }>
                        {diagnostics.rank_deficient
                            ? "Rank deficient"
                            : "Not rank deficient"}
                    </div>

                    <div className="cartesian-muted">
                        Singular values
                    </div>

                    <div className="cartesian-singular-values">
                        {diagnostics.singular_values.map(
                            (value, index) => (
                                <span key={index}>
                                    {value.toExponential(3)}
                                </span>
                            ),
                        )}
                    </div>

                    <details className="cartesian-details">
                        <summary>Jacobian matrix</summary>

                        <div className="cartesian-matrix-scroll">
                            <table className="cartesian-matrix">
                                <thead>
                                    <tr>
                                        <th>Axis</th>

                                        {result.columns.map(
                                            (column, index) => (
                                                <th
                                                    key={index}
                                                    title={
                                                        column.joint_name
                                                    }
                                                >
                                                    {column.joint_name}
                                                    {column.local_dof_index
                                                        > 0
                                                        ? `:${column.local_dof_index}`
                                                        : ""}
                                                </th>
                                            ),
                                        )}
                                    </tr>
                                </thead>

                                <tbody>
                                    {matrix.map((row, index) => (
                                        <tr key={index}>
                                            <th>{labels[index]}</th>

                                            {row.map((value, col) => (
                                                <td key={col}>
                                                    {value.toFixed(4)}
                                                </td>
                                            ))}
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                    </details>

                    <div className="cartesian-muted">
                        Snapshot: {result.snapshot_time.toFixed(3)} s.
                        Full Jacobian diagnostics combine
                        translational and rotational units.
                    </div>
                </>
            )}
        </div>
    );
}
