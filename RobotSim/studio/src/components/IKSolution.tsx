import type {
    IKResult,
    IKIteration,
} from "../types/kinematics";

import {
    RAD_TO_DEG,
} from "../utils/cartesianMath";

interface Props {
    result: IKResult;
    invalidReason: string | null;
}

function Metric({
    label,
    value,
}: {
    label: string;
    value: string | number;
}) {
    return (
        <div className="cartesian-metric">
            <span>{label}</span>
            <strong>{value}</strong>
        </div>
    );
}

function ConvergencePlot({
    history,
}: {
    history: IKIteration[];
}) {
    if (history.length < 2) {
        return (
            <div className="cartesian-muted">
                No iterative convergence history.
            </div>
        );
    }

    const width = 240;
    const height = 100;
    const padding = 12;

    const errors = history.map(
        entry => Math.log10(
            Math.max(entry.weighted_error, 1e-12),
        ),
    );

    const minimum = Math.min(...errors);
    const maximum = Math.max(...errors);

    const range = Math.max(
        maximum - minimum,
        1e-9,
    );

    const points = errors.map((error, index) => {
        const x = padding
            + index / (errors.length - 1)
            * (width - 2 * padding);

        const y = height - padding
            - (error - minimum) / range
            * (height - 2 * padding);

        return `${x},${y}`;
    }).join(" ");

    return (
        <div className="cartesian-convergence">
            <div className="cartesian-muted">
                Weighted error (log scale)
            </div>

            <svg
                viewBox={`0 0 ${width} ${height}`}
                role="img"
                aria-label="IK convergence history"
            >
                <line
                    x1={padding}
                    y1={height - padding}
                    x2={width - padding}
                    y2={height - padding}
                    stroke="currentColor"
                    opacity={0.2}
                />

                <line
                    x1={padding}
                    y1={padding}
                    x2={padding}
                    y2={height - padding}
                    stroke="currentColor"
                    opacity={0.2}
                />

                <polyline
                    points={points}
                    fill="none"
                    stroke="#4cc9a7"
                    strokeWidth={2}
                />
            </svg>

            <div className="cartesian-plot-caption">
                <span>Iteration 0</span>
                <span>
                    Iteration {history.at(-1)?.iteration}
                </span>
            </div>
        </div>
    );
}

export default function IKSolution({
    result,
    invalidReason,
}: Props) {
    const statusLabel = {
        converged: "Converged",
        stalled: "Stalled",
        max_iterations: "Iteration limit",
    }[result.status];

    return (
        <div className="cartesian-solution">
            <div className={
                "cartesian-status "
                + (result.success
                    ? "status-success"
                    : "status-warning")
            }>
                {statusLabel}
            </div>

            <Metric
                label="Iterations"
                value={result.iterations}
            />

            <Metric
                label="Position error"
                value={
                    `${(result.position_error * 1000)
                        .toFixed(4)} mm`
                }
            />

            <Metric
                label="Rotation error"
                value={
                    `${(result.orientation_error * RAD_TO_DEG)
                        .toFixed(4)}°`
                }
            />

            <Metric
                label="Weighted error"
                value={result.weighted_error.toExponential(3)}
            />

            <Metric
                label="Solve time"
                value={`${result.elapsed_ms.toFixed(3)} ms`}
            />

            <Metric
                label="Snapshot time"
                value={`${result.snapshot_time.toFixed(3)} s`}
            />

            {invalidReason && result.success && (
                <div className="cartesian-warning">
                    {invalidReason}
                </div>
            )}

            {!result.success && (
                <div className="cartesian-warning">
                    The solver did not satisfy the requested
                    tolerances. Execution is disabled.
                </div>
            )}

            <details className="cartesian-details">
                <summary>Joint solution</summary>

                <div className="cartesian-section-content">
                    {Object.entries(
                        result.joint_positions,
                    ).map(([name, value]) => (
                        <Metric
                            key={name}
                            label={name}
                            value={value.toFixed(6)}
                        />
                    ))}

                    <div className="cartesian-muted">
                        Native joint units: radians or metres.
                    </div>
                </div>
            </details>

            <details className="cartesian-details">
                <summary>Convergence history</summary>

                <ConvergencePlot history={result.history} />
            </details>
        </div>
    );
}
