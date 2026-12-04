import type {

    SimulationInfo,

    TelemetryMessage,

} from "../types/robotsim";


interface StatusBarProps {

    simulation: SimulationInfo | null;

    telemetry: TelemetryMessage | null;

    connected: boolean;

    fps: number;
}


export default function StatusBar({

    simulation,

    telemetry,

    connected,

    fps,

}: StatusBarProps) {

    const stats =

        telemetry?.statistics

        ?? simulation?.statistics;

    const status =

        telemetry?.status

        ?? simulation?.status

        ?? "offline";

    const physicsFrequency = simulation

        ? 1 / simulation.model.timestep

        : 0;

    return (

        <footer className="status-bar">

            <span className="status-item">

                <i className={

                    `status-dot ${connected ? "online" : ""}`
                } />

                {connected ? "Connected" : "Disconnected"}

            </span>

            <span className={`simulation-status ${status}`}>

                {status.toUpperCase()}

            </span>

            <span>

                Sim: {stats?.simulation_time.toFixed(3) ?? "0.000"} s

            </span>

            <span>

                Steps: {stats?.step_count ?? 0}

            </span>

            <span>

                Physics: {physicsFrequency.toFixed(0)} Hz

            </span>

            <span>

                RTF: {stats?.realtime_factor.toFixed(2) ?? "0.00"}x

            </span>

            <span className="status-spacer" />

            <span>

                Render: {fps} FPS

            </span>

            <span>

                API v1

            </span>

        </footer>
    );
}
